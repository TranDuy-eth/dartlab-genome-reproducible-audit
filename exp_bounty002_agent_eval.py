"""
Bounty #002 (POIDH Base #1618): Agent Integration & Computational Utility Evaluation
Matched Baseline (without Genome) vs. Genome-Equipped (six-engine-preview) Benchmark
plus systematic autonomous-agent UX & integration blocker probes.
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-1617")
ENGINE_DIR = REPO_ROOT / "engines" / "six-engine-preview"
OUTPUT_JSON = REPO_ROOT / "experiments" / "exp_bounty002_results.json"


def timed_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    try:
        res = fn(*args, **kwargs)
        err = None
    except Exception as exc:  # noqa: BLE001
        res = None
        err = f"{type(exc).__name__}: {exc}"
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res, err, round(dt_ms, 4)


# ---------------------------------------------------------------------------
# Baseline (without Genome) implementations
# ---------------------------------------------------------------------------

def baseline_regret_uniform(payoffs: list[list[float]]) -> dict:
    """Uncalibrated uniform mix baseline for a 2x3 zero-sum game."""
    m = len(payoffs)
    n = len(payoffs[0])
    p = [1.0 / m] * m
    q = [1.0 / n] * n
    cols = list(zip(*payoffs))
    lower = min(sum(col[i] * p[i] for i in range(m)) for col in cols)
    upper = max(sum(row[j] * q[j] for j in range(n)) for row in payoffs)
    return {
        "row_policy": p,
        "column_policy": q,
        "lower_value": lower,
        "upper_value": upper,
        "duality_gap": max(0.0, upper - lower),
    }


def baseline_push_sum_10step(initial: list[float], edges: list[list[int]], steps: int = 10) -> dict:
    """Short-budget 10-step push-sum baseline."""
    n = len(initial)
    out = [{i} for i in range(n)]
    for u, v in edges:
        out[u].add(v)
    x = [float(v) for v in initial]
    w = [1.0] * n
    for _ in range(steps):
        y = [0.0] * n
        v = [0.0] * n
        for i, nbrs in enumerate(out):
            share_x = x[i] / len(nbrs)
            share_w = w[i] / len(nbrs)
            for j in nbrs:
                y[j] += share_x
                v[j] += share_w
        x, w = y, v
    ratios = [a / b for a, b in zip(x, w)]
    mean = sum(initial) / n
    return {
        "estimates": ratios,
        "initial_mean": mean,
        "max_error": max(abs(r - mean) for r in ratios),
    }


def baseline_ramsey_greedy(nodes: int) -> dict:
    """Greedy sequential 2-coloring heuristic (0=blue, 1=red) avoiding monochromatic triangles."""
    edges = list(combinations(range(nodes), 2))
    color = {}
    for e in edges:
        u, v = e
        # Try red (1) first; if it forms a red triangle with already-colored edges, use blue (0)
        forms_red_tri = False
        forms_blue_tri = False
        for w in range(nodes):
            if w == u or w == v:
                continue
            e1 = tuple(sorted((u, w)))
            e2 = tuple(sorted((v, w)))
            if e1 in color and e2 in color:
                if color[e1] == 1 and color[e2] == 1:
                    forms_red_tri = True
                if color[e1] == 0 and color[e2] == 0:
                    forms_blue_tri = True
        if not forms_red_tri:
            color[e] = 1
        elif not forms_blue_tri:
            color[e] = 0
        else:
            # Forced monochromatic triangle; greedy fails
            return {"status": "FAILED_GREEDY", "triangle_free": False, "edges_colored": len(color)}
    # Verify if truly triangle-free
    for a, b, c in combinations(range(nodes), 3):
        cols = {color[(a, b)], color[(a, c)], color[(b, c)]}
        if len(cols) == 1:
            return {"status": "MONOCHROMATIC_TRIANGLE", "triangle_free": False}
    return {"status": "COUNTEREXAMPLE_FOUND", "triangle_free": True}


def baseline_causal_diff_in_means(rows: list[dict], treatment: str = "t", outcome: str = "y") -> dict:
    """Naive difference-in-means ignoring confounders."""
    y1 = [r[outcome] for r in rows if r[treatment] == 1]
    y0 = [r[outcome] for r in rows if r[treatment] == 0]
    return {"estimate": sum(y1) / len(y1) - sum(y0) / len(y0)}


def baseline_queue_naive(arrival_rate: float, service_rate: float) -> dict:
    """Naive float division without stability guard."""
    rho = arrival_rate / service_rate
    return {
        "utilization": rho,
        "mean_system_time": 1.0 / (service_rate - arrival_rate),
        "mean_wait_queue": rho / (service_rate - arrival_rate),
    }


# ---------------------------------------------------------------------------
# Benchmark suite
# ---------------------------------------------------------------------------

def run_benchmarks() -> dict:
    sys.path.insert(0, str(ENGINE_DIR))
    from regret_matching import regret  # type: ignore
    from push_sum import push_sum  # type: ignore
    from ramsey import ramsey  # type: ignore
    from causal import estimate  # type: ignore
    from queue_mm1 import queue  # type: ignore

    results = {}

    # 1. Regret Matching: 2x3 zero-sum game with exact value = 1.0, p* = [0.6, 0.4], q* = [0.5, 0.5, 0.0]
    payoffs = [[3, -1, 2], [-2, 4, 0]]
    exact_val = 1.0
    b_res, b_err, b_ms = timed_call(baseline_regret_uniform, payoffs)
    g_res, g_err, g_ms = timed_call(regret, {"payoffs": payoffs, "steps": 10000})
    g_mid = 0.5 * (g_res["lower_value"] + g_res["upper_value"])
    results["task1_regret_matching"] = {
        "exact_value": exact_val,
        "baseline": {
            "method": "uncalibrated_uniform_mix",
            "duality_gap": round(b_res["duality_gap"], 6),
            "value_error": round(abs(0.5 * (b_res["lower_value"] + b_res["upper_value"]) - exact_val), 6),
            "runtime_ms": b_ms,
            "error": b_err,
        },
        "genome": {
            "method": "regret_matching.regret(steps=10000)",
            "lower_value": round(g_res["lower_value"], 6),
            "upper_value": round(g_res["upper_value"], 6),
            "duality_gap": round(g_res["duality_gap"], 6),
            "value_error": round(abs(g_mid - exact_val), 6),
            "row_policy": [round(x, 6) for x in g_res["row_policy"]],
            "runtime_ms": g_ms,
            "error": g_err,
        },
    }

    # 2. Push-Sum Consensus: 5-node directed cycle + chord
    initial = [1.0, 4.0, 9.0, 16.0, 20.0]
    edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2]]
    exact_mean = 10.0
    b_res, b_err, b_ms = timed_call(baseline_push_sum_10step, initial, edges, 10)
    g_res, g_err, g_ms = timed_call(push_sum, {"initial": initial, "edges": edges, "steps": 200})
    results["task2_push_sum"] = {
        "exact_mean": exact_mean,
        "baseline": {
            "method": "10_step_push_sum",
            "max_error": round(b_res["max_error"], 6),
            "runtime_ms": b_ms,
            "error": b_err,
        },
        "genome": {
            "method": "push_sum.push_sum(steps=200)",
            "max_error": g_res["max_error"],
            "weight_error": g_res["weight_error"],
            "mass_error": g_res["mass_error"],
            "runtime_ms": g_ms,
            "error": g_err,
        },
    }

    # 3. Ramsey R(3,3) = 6 on K5 and K6
    b_k5, _, b_k5_ms = timed_call(baseline_ramsey_greedy, 5)
    b_k6, _, b_k6_ms = timed_call(baseline_ramsey_greedy, 6)
    g_k5, _, g_k5_ms = timed_call(ramsey, {"nodes": 5})
    g_k6, _, g_k6_ms = timed_call(ramsey, {"nodes": 6})
    results["task3_ramsey_r33"] = {
        "exact_truth": {"K5": "COUNTEREXAMPLE (triangle-free 2-coloring exists)", "K6": "EXHAUSTED (R(3,3)=6)"},
        "baseline": {
            "method": "greedy_sequential_edge_coloring",
            "K5_result": b_k5,
            "K5_runtime_ms": b_k5_ms,
            "K6_result": b_k6,
            "K6_runtime_ms": b_k6_ms,
        },
        "genome": {
            "method": "ramsey.ramsey",
            "K5_status": g_k5["status"],
            "K5_colourings_examined": g_k5["colourings_examined"],
            "K5_runtime_ms": g_k5_ms,
            "K6_status": g_k6["status"],
            "K6_colourings_examined": g_k6["colourings_examined"],
            "K6_runtime_ms": g_k6_ms,
        },
    }

    # 4. Causal Backdoor Adjustment (Simpson's Paradox: true ATE = -1.0, naive = +5.4)
    rows = (
        [{"z": 0, "t": 0, "y": 2}] * 90
        + [{"z": 0, "t": 1, "y": 1}] * 10
        + [{"z": 1, "t": 0, "y": 10}] * 10
        + [{"z": 1, "t": 1, "y": 9}] * 90
    )
    protocol = {
        "treatment": "t",
        "outcome": "y",
        "estimand": "ATE",
        "selection": "unselected",
        "confounders": ["z"],
        "mediators": [],
        "colliders": [],
        "adjust": ["z"],
        "observed": ["z", "t", "y"],
        "edges": [["z", "t"], ["z", "y"], ["t", "y"]],
        "consistency": True,
        "exchangeability": True,
        "measurement": True,
        "temporal_order": True,
        "no_interference": True,
        "positivity": True,
    }
    b_res, b_err, b_ms = timed_call(baseline_causal_diff_in_means, rows)
    g_res, g_err, g_ms = timed_call(estimate, protocol, rows)
    results["task4_causal_simpson"] = {
        "exact_ate": -1.0,
        "baseline": {
            "method": "naive_diff_in_means",
            "estimate": round(b_res["estimate"], 6),
            "abs_error": round(abs(b_res["estimate"] - (-1.0)), 6),
            "sign_reversed": b_res["estimate"] > 0,
            "runtime_ms": b_ms,
            "error": b_err,
        },
        "genome": {
            "method": "causal.estimate(adjust=['z'])",
            "status": g_res["status"],
            "estimate": g_res["estimate"],
            "ipw": g_res["ipw"],
            "abs_error": abs(g_res["estimate"] - (-1.0)),
            "runtime_ms": g_ms,
            "error": g_err,
        },
    }

    # 5. M/M/1 Heavy-Traffic & Unstable Boundary
    # Heavy traffic: lam=0.999999, mu=1.0 -> exact W_s = 1_000_000.0
    # Unstable boundary: lam=1.0, mu=1.0 -> exact = None (unstable)
    b_ht, b_ht_err, b_ht_ms = timed_call(baseline_queue_naive, 0.999999, 1.0)
    b_un, b_un_err, b_un_ms = timed_call(baseline_queue_naive, 1.0, 1.0)
    b_sup, b_sup_err, _ = timed_call(baseline_queue_naive, 1.5, 1.0)

    g_ht, g_ht_err, g_ht_ms = timed_call(queue, {"arrival_rate": 0.999999, "service_rate": 1.0})
    g_un, g_un_err, g_un_ms = timed_call(queue, {"arrival_rate": 1.0, "service_rate": 1.0})
    g_sup, g_sup_err, _ = timed_call(queue, {"arrival_rate": 1.5, "service_rate": 1.0})

    exact_ht = 1.0 / (1.0 - 0.999999)
    results["task5_queue_mm1"] = {
        "exact_heavy_traffic_W_s": exact_ht,
        "baseline": {
            "method": "naive_float_division_unguarded",
            "heavy_traffic_W_s": b_ht["mean_system_time"],
            "heavy_traffic_rel_err": abs(b_ht["mean_system_time"] - exact_ht) / exact_ht,
            "heavy_traffic_ms": b_ht_ms,
            "boundary_rho_1_error": b_un_err,
            "boundary_rho_1_ms": b_un_ms,
            "supercritical_rho_1_5_W_s": b_sup["mean_system_time"],
        },
        "genome": {
            "method": "queue_mm1.queue",
            "heavy_traffic_W_s": g_ht["mean_system_time"],
            "heavy_traffic_stable": g_ht["stable"],
            "heavy_traffic_rel_err": abs(g_ht["mean_system_time"] - exact_ht) / exact_ht,
            "heavy_traffic_ms": g_ht_ms,
            "boundary_rho_1_stable": g_un["stable"],
            "boundary_rho_1_W_s": g_un["mean_system_time"],
            "boundary_rho_1_ms": g_un_ms,
            "supercritical_rho_1_5_stable": g_sup["stable"],
            "supercritical_rho_1_5_W_s": g_sup["mean_system_time"],
        },
    }

    return results


# ---------------------------------------------------------------------------
# Integration & UX Blocker Probes
# ---------------------------------------------------------------------------

def run_blocker_probes() -> dict:
    sys.path.insert(0, str(ENGINE_DIR))
    from causal import estimate  # type: ignore
    from push_sum import push_sum  # type: ignore
    from regret_matching import regret  # type: ignore

    blockers = {}

    # Blocker 1: Windows python Store-alias vs py
    py_which = shutil.which("python")
    try:
        proc = subprocess.run(
            ["python", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        python_cmd_rc = proc.returncode
        python_cmd_out = (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        python_cmd_rc = -1
        python_cmd_out = f"{type(exc).__name__}: {exc}"

    blockers["blocker1_windows_python_alias"] = {
        "shutil_which_python": py_which,
        "python_version_rc": python_cmd_rc,
        "python_version_output": python_cmd_out,
        "active_sys_executable": sys.executable,
        "active_python_version": platform.python_version(),
        "is_store_alias_trap": bool(py_which and "WindowsApps" in py_which and python_cmd_rc != 0),
    }

    # Blocker 2: Packaging / Schema / MCP discoverability
    has_pyproject = (REPO_ROOT / "pyproject.toml").exists() or (ENGINE_DIR / "pyproject.toml").exists()
    has_setup = (REPO_ROOT / "setup.py").exists() or (ENGINE_DIR / "setup.py").exists()
    schema_files = [str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob("*.schema.json")]
    # Test importing regret_matching from REPO_ROOT without ENGINE_DIR in sys.path
    import_probe = subprocess.run(
        [sys.executable, "-c", "import regret_matching"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=5,
    )
    blockers["blocker2_no_packaging_or_schema"] = {
        "has_pyproject_toml": has_pyproject,
        "has_setup_py": has_setup,
        "json_schema_files": schema_files,
        "import_from_repo_root_rc": import_probe.returncode,
        "import_from_repo_root_stderr": import_probe.stderr.strip().splitlines()[-1] if import_probe.stderr else "",
    }

    # Blocker 3a: causal.estimate rejecting pure RCTs (edges=[])
    rct_protocol = {
        "treatment": "t",
        "outcome": "y",
        "estimand": "ATE",
        "selection": "unselected",
        "confounders": [],
        "mediators": [],
        "colliders": [],
        "adjust": [],
        "observed": ["t", "y"],
        "edges": [],
        "consistency": True,
        "exchangeability": True,
        "measurement": True,
        "temporal_order": True,
        "no_interference": True,
        "positivity": True,
    }
    rct_rows = [{"t": 0, "y": 1}, {"t": 1, "y": 3}]
    rct_res = estimate(rct_protocol, rct_rows)

    # Blocker 3b: causal.estimate silent near-positivity blowup (e = 0.001)
    near_pos_protocol = {
        "treatment": "t",
        "outcome": "y",
        "estimand": "ATE",
        "selection": "unselected",
        "confounders": ["z"],
        "mediators": [],
        "colliders": [],
        "adjust": ["z"],
        "observed": ["z", "t", "y"],
        "edges": [["z", "t"], ["z", "y"], ["t", "y"]],
        "consistency": True,
        "exchangeability": True,
        "measurement": True,
        "temporal_order": True,
        "no_interference": True,
        "positivity": True,
    }
    near_pos_rows = (
        [{"z": 0, "t": 0, "y": 0}] * 999
        + [{"z": 0, "t": 1, "y": 1000}] * 1
        + [{"z": 1, "t": 0, "y": 0}] * 500
        + [{"z": 1, "t": 1, "y": 2}] * 500
    )
    near_pos_res = estimate(near_pos_protocol, near_pos_rows)

    blockers["blocker3_causal_rct_and_near_positivity"] = {
        "pure_rct_empty_edges_result": rct_res,
        "near_positivity_e_0_001_result": near_pos_res,
    }

    # Blocker 4a: push_sum node-order cancellation
    ps_edges = [[0, 1], [1, 2], [2, 0]]
    ps_order1 = push_sum({"initial": [1e9, -1e9, 1.0], "edges": ps_edges, "steps": 200})
    ps_order2 = push_sum({"initial": [1.0, 1e9, -1e9], "edges": ps_edges, "steps": 200})

    # Blocker 4b: regret_matching steps<=10000 mixed-scale trap (1e9 vs 1)
    rm_mixed = regret({"payoffs": [[1e9, 0], [0, 1]], "steps": 10000})

    blockers["blocker4_numerical_and_budget_traps"] = {
        "push_sum_order_1_mass_error": ps_order1["mass_error"],
        "push_sum_order_1_max_error": ps_order1["max_error"],
        "push_sum_order_2_mass_error": ps_order2["mass_error"],
        "push_sum_order_2_max_error": ps_order2["max_error"],
        "regret_mixed_scale_1e9_duality_gap": rm_mixed["duality_gap"],
        "regret_mixed_scale_lower_value": rm_mixed["lower_value"],
        "regret_mixed_scale_upper_value": rm_mixed["upper_value"],
    }

    return blockers


def main() -> int:
    git_proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=5,
    )
    commit_sha = git_proc.stdout.strip() if git_proc.returncode == 0 else "unknown"

    report = {
        "metadata": {
            "bounty": "POIDH Base #1618 / Bounty #002",
            "repo": "https://github.com/ivxxbeats/DartLab-Genome",
            "commit": commit_sha,
            "os": platform.platform(),
            "python": platform.python_version(),
            "cwd": os.getcwd(),
        },
        "benchmarks": run_benchmarks(),
        "integration_blockers": run_blocker_probes(),
    }

    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
