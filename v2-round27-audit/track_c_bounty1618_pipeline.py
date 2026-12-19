#!/usr/bin/env python3
"""
V2 Track C Multi-Engine Lab #1618 (POIDH #1618 / Discussion #8 V2 Addendum).
Seed: 20261219

1. Scientific Investigation:
   Decentralized Multi-Site Causal Meta-Analysis Under Confounding, Positivity Skew,
   and Site Baseline Offset (500 synthetic multi-site trials across K = 10 sites).
   Compares:
     - Baseline Agent (No Genome Access)
     - Genome v0.1.0-preview Ungated Agent (causal.py + push_sum.py)
     - Genome Round-27 Gated Laboratory Agent
       (causal.identify -> stratified_diagnostics + sample_warning
        -> exact_math_hardened.solve -> alpha_solvers.consensus)
     - Plus cross-engine integration seam fix in Regime III:
       raw alpha_solvers.consensus (tolerance=1e-6) vs tolerance-rescaled
       alpha_solvers.consensus + numerical_audit.exact_sum_audit.

2. Paired Comparative Performance & Resource Benchmark:
   v0.1.0-preview vs Round 19-27 Alpha (200 paired calls each), measuring
   perf_counter_ns (median, p95) and tracemalloc peak KiB.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction
from pathlib import Path

UPSTREAM_ROOT = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-v2\upstream")
ENGINES_PREVIEW = UPSTREAM_ROOT / "engines" / "six-engine-preview"
ENGINES_RESEARCH = UPSTREAM_ROOT / "engines" / "math-research-preview"
ENGINES_ALPHA = UPSTREAM_ROOT / "engines" / "genome-engine-alpha"

for p in (str(ENGINES_PREVIEW), str(ENGINES_RESEARCH), str(ENGINES_ALPHA)):
    if p not in sys.path:
        sys.path.insert(0, p)

import alpha_solvers  # noqa: E402
import causal  # noqa: E402
import engine_improvements  # noqa: E402
import exact_math_hardened  # noqa: E402
import numerical_audit  # noqa: E402
import push_sum  # noqa: E402
import ramsey  # noqa: E402
import regret_matching  # noqa: E402

SEED = 20261219
K_SITES = 10
OUTPUT_PATH = Path(__file__).resolve().parent / "track_c_results.json"

# Strongly-connected directed topology over K=10 research sites (ring + chords)
SITE_EDGES = [[i, (i + 1) % K_SITES] for i in range(K_SITES)] + [
    [0, 3],
    [2, 7],
    [5, 9],
    [8, 2],
]

CAUSAL_PROTOCOL = {
    "treatment": "t",
    "outcome": "y",
    "estimand": "ATE",
    "selection": "unselected",
    "consistency": True,
    "exchangeability": True,
    "measurement": True,
    "temporal_order": True,
    "no_interference": True,
    "positivity": True,
    "confounders": ["z"],
    "mediators": [],
    "colliders": ["c"],
    "adjust": ["z"],
    "observed": ["z", "t", "y", "c"],
    "edges": [["z", "t"], ["z", "y"], ["t", "y"], ["t", "c"], ["y", "c"]],
}


def _gen_site_rows(
    rng: random.Random,
    n_per_stratum: int,
    p_treat_z0: float,
    p_treat_z1: float,
    tau_z0: float,
    tau_z1: float,
    noise_sd: float = 0.6,
    force_min_arm: int | None = None,
    arm_violation: str | None = None,
) -> tuple[list[dict], list[list[list[float]]]]:
    """
    Generate stratified (z, t, y, c) rows for one site under:
      z -> t, z -> y, t -> y, and collider t -> c <- y.
    Simpson's reversal setup:
      z=0 has low baseline y (0.0) and high treatment rate (p_treat_z0=0.80)
      z=1 has high baseline y (10.0) and low treatment rate (p_treat_z1=0.20)
    so naive pooled difference-in-means flips negative while true ATE = 0.5*(tau_z0+tau_z1) > 0.
    """
    groups: list[list[list[float]]] = [[[], []], [[], []]]
    rows: list[dict] = []

    for z_val, p_t, base_y, tau in (
        (0, p_treat_z0, 0.0, tau_z0),
        (1, p_treat_z1, 10.0, tau_z1),
    ):
        t_list = [1 if rng.random() < p_t else 0 for _ in range(n_per_stratum)]
        if force_min_arm is not None:
            # Ensure at least force_min_arm units in both arms of this stratum
            n1 = sum(t_list)
            if n1 < force_min_arm:
                idxs = [i for i, v in enumerate(t_list) if v == 0]
                for i in idxs[: force_min_arm - n1]:
                    t_list[i] = 1
            elif n_per_stratum - n1 < force_min_arm:
                idxs = [i for i, v in enumerate(t_list) if v == 1]
                for i in idxs[: force_min_arm - (n_per_stratum - n1)]:
                    t_list[i] = 0

        if arm_violation == "zero" and z_val == 1:
            t_list = [0] * n_per_stratum
        elif arm_violation == "one" and z_val == 1:
            t_list = [0] * (n_per_stratum - 1) + [1]

        for t_val in t_list:
            y_val = base_y + tau * t_val + rng.gauss(0.0, noise_sd)
            c_val = int((t_val == 1) or (y_val > 5.0))
            rows.append({"z": z_val, "t": t_val, "y": y_val, "c": c_val})
            groups[z_val][t_val].append(y_val)

    return rows, groups


def _naive_pooled_ate(site_rows_list: list[list[dict]]) -> float:
    y1, y0 = [], []
    for rows in site_rows_list:
        for r in rows:
            if r["t"] == 1:
                y1.append(r["y"])
            else:
                y0.append(r["y"])
    if not y1 or not y0:
        return 0.0
    return (math.fsum(y1) / len(y1)) - (math.fsum(y0) / len(y0))


def _exact_rational_str(val: float, max_denom: int = 10**9) -> str:
    return str(Fraction(val).limit_denominator(max_denom))


def _rmse(errors: list[float]) -> float:
    return math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else 0.0


def run_causal_investigation(rng: random.Random) -> dict:
    # Verify collider trap gate on causal.identify
    bad_protocol = dict(CAUSAL_PROTOCOL, adjust=["z", "c"])
    collider_check = causal.identify(bad_protocol)
    good_check = causal.identify(CAUSAL_PROTOCOL)

    regimes_spec = [
        ("Regime_I_Well_Overlapped", 200),
        ("Regime_II_Positivity_Violation", 150),
        ("Regime_III_Baseline_Offset", 150),
    ]

    summary: dict[str, dict] = {}

    for regime_name, n_trials in regimes_spec:
        baseline_errors: list[float] = []
        baseline_sign_reversals = 0

        preview_errors: list[float] = []
        preview_abstains = 0
        preview_false_confident = 0

        r27_raw_errors: list[float] = []
        r27_raw_site_max_errs: list[float] = []
        r27_fixed_errors: list[float] = []
        r27_fixed_site_max_errs: list[float] = []
        r27_abstains = 0
        r27_false_confident = 0
        r27_ivw_solved = 0
        r27_sum_audit_naive_errs: list[float] = []
        r27_sum_audit_comp_errs: list[float] = []

        for trial_idx in range(n_trials):
            tau_z0 = 1.5 + rng.uniform(-0.2, 0.2)
            tau_z1 = 3.5 + rng.uniform(-0.2, 0.2)
            true_ate = 0.5 * (tau_z0 + tau_z1)

            site_rows_list: list[list[dict]] = []
            site_groups_list: list[list[list[list[float]]]] = []
            site_offsets = [0.0] * K_SITES

            if regime_name == "Regime_I_Well_Overlapped":
                for _ in range(K_SITES):
                    rows, groups = _gen_site_rows(
                        rng,
                        n_per_stratum=30,
                        p_treat_z0=0.80,
                        p_treat_z1=0.20,
                        tau_z0=tau_z0,
                        tau_z1=tau_z1,
                        force_min_arm=4,
                    )
                    site_rows_list.append(rows)
                    site_groups_list.append(groups)

            elif regime_name == "Regime_II_Positivity_Violation":
                # Alternate between 0-arm and 1-arm violations at site 0
                viol_kind = "zero" if (trial_idx % 2 == 0) else "one"
                for k in range(K_SITES):
                    rows, groups = _gen_site_rows(
                        rng,
                        n_per_stratum=25,
                        p_treat_z0=0.80,
                        p_treat_z1=0.20,
                        tau_z0=tau_z0,
                        tau_z1=tau_z1,
                        force_min_arm=4 if k > 0 else None,
                        arm_violation=viol_kind if k == 0 else None,
                    )
                    site_rows_list.append(rows)
                    site_groups_list.append(groups)

            elif regime_name == "Regime_III_Baseline_Offset":
                # Two sites carry +-1e8 instrumentation baseline offsets
                site_offsets[0] = 1e8
                site_offsets[1] = -1e8
                for _ in range(K_SITES):
                    rows, groups = _gen_site_rows(
                        rng,
                        n_per_stratum=35,
                        p_treat_z0=0.80,
                        p_treat_z1=0.20,
                        tau_z0=tau_z0,
                        tau_z1=tau_z1,
                        force_min_arm=5,
                    )
                    site_rows_list.append(rows)
                    site_groups_list.append(groups)

            # 1. Baseline Agent (No Genome Access)
            base_est = _naive_pooled_ate(site_rows_list)
            baseline_errors.append(base_est - true_ate)
            if base_est <= 0.0 < true_ate:
                baseline_sign_reversals += 1

            # 2. Genome v0.1.0-preview Ungated Agent (causal.py + push_sum.py)
            prev_site_ests = []
            prev_abstained = False
            for k in range(K_SITES):
                res = causal.estimate(CAUSAL_PROTOCOL, site_rows_list[k])
                if res["status"] == "ABSTAIN":
                    prev_abstained = True
                    break
                prev_site_ests.append(res["estimate"] + site_offsets[k])

            if prev_abstained:
                preview_abstains += 1
            else:
                if regime_name == "Regime_II_Positivity_Violation":
                    preview_false_confident += 1
                ps_res = push_sum.push_sum(
                    {"initial": prev_site_ests, "edges": SITE_EDGES, "steps": 200}
                )
                prev_est = ps_res["initial_mean"] if not ps_res["estimates"] else sum(ps_res["estimates"]) / K_SITES
                preview_errors.append(prev_est - true_ate)

            # 3. Genome Round-27 Gated Laboratory Agent
            id_dec = causal.identify(CAUSAL_PROTOCOL)
            if id_dec["status"] == "ABSTAIN":
                r27_abstains += 1
                continue

            site_diags = []
            site_abstained = False
            for k in range(K_SITES):
                groups = site_groups_list[k]
                # sample_warning check per stratum arm
                min_arm_k = min(len(arm) for g in groups for arm in g)
                sw = numerical_audit.sample_warning(min_arm_k, minimum=2)
                diag = engine_improvements.stratified_diagnostics(groups)
                if sw["status"] == "insufficient" or diag["status"] == "ABSTAIN":
                    site_abstained = True
                    break
                site_diags.append(diag)

            if site_abstained:
                r27_abstains += 1
                continue

            if regime_name == "Regime_II_Positivity_Violation":
                r27_false_confident += 1

            # Inverse-variance / Rosenbaum-style sensitivity check via exact_math_hardened.solve
            # 2x2 system: [sum w_k, sum w_k * 0] [theta] = [sum w_k * ate_k]
            # with sensitivity bias parameter delta_0 = 0 (unconfounded baseline check)
            sum_w = Fraction(0)
            sum_w_ate = Fraction(0)
            r27_site_ests: list[float] = []
            for k, diag in enumerate(site_diags):
                ate_f = Fraction(diag["ate_exact"]).limit_denominator(10**9)
                se_val = max(diag["se"], 1e-6)
                w_k = Fraction(1.0 / (se_val * se_val)).limit_denominator(10**6)
                sum_w += w_k
                sum_w_ate += w_k * ate_f
                r27_site_ests.append(float(ate_f) + site_offsets[k])

            ivw_sol = exact_math_hardened.solve(
                [[_exact_rational_str(float(sum_w), 10**6), "0"], ["0", "1"]],
                [_exact_rational_str(float(sum_w_ate), 10**6), "0"],
            )
            if ivw_sol["status"] == "unique":
                r27_ivw_solved += 1

            # Raw alpha_solvers.consensus (tolerance=1e-6)
            exact_site_mean = math.fsum(r27_site_ests) / K_SITES
            raw_cons = alpha_solvers.consensus(
                r27_site_ests, SITE_EDGES, budget=1000, tolerance=1e-6
            )
            raw_est = sum(raw_cons["estimates"]) / K_SITES
            r27_raw_errors.append(raw_est - true_ate)
            r27_raw_site_max_errs.append(max(abs(v - exact_site_mean) for v in raw_cons["estimates"]))

            # Tolerance-rescaled alpha_solvers.consensus + numerical_audit.exact_sum_audit
            scale = max(map(abs, r27_site_ests)) or 1.0
            tight_tol = max(1e-15, min(1e-6, 1e-9 / scale))
            fixed_cons = alpha_solvers.consensus(
                r27_site_ests, SITE_EDGES, budget=1000, tolerance=tight_tol
            )
            sum_audit = numerical_audit.exact_sum_audit(fixed_cons["estimates"])
            fixed_est = float(sum_audit["compensated"]["value"]) / K_SITES
            r27_fixed_errors.append(fixed_est - true_ate)
            r27_fixed_site_max_errs.append(max(abs(v - exact_site_mean) for v in fixed_cons["estimates"]))
            r27_sum_audit_naive_errs.append(float(Fraction(sum_audit["naive"]["absolute_error"])))
            r27_sum_audit_comp_errs.append(float(Fraction(sum_audit["compensated"]["absolute_error"])))

        summary[regime_name] = {
            "trials": n_trials,
            "baseline": {
                "rmse": _rmse(baseline_errors),
                "mae": sum(abs(e) for e in baseline_errors) / len(baseline_errors),
                "sign_reversal_rate": baseline_sign_reversals / n_trials,
                "abstention_rate": 0.0,
                "false_confident_rate": 1.0 if regime_name == "Regime_II_Positivity_Violation" else 0.0,
            },
            "preview_v010_ungated": {
                "rmse": _rmse(preview_errors) if preview_errors else None,
                "mae": (sum(abs(e) for e in preview_errors) / len(preview_errors)) if preview_errors else None,
                "abstention_rate": preview_abstains / n_trials,
                "false_confident_rate": preview_false_confident / n_trials,
            },
            "round27_gated_raw_consensus": {
                "rmse": _rmse(r27_raw_errors) if r27_raw_errors else None,
                "max_abs_error": max((abs(e) for e in r27_raw_errors), default=None),
                "consensus_max_site_error": max(r27_raw_site_max_errs, default=None),
                "abstention_rate": r27_abstains / n_trials,
                "false_confident_rate": r27_false_confident / n_trials,
            },
            "round27_gated_seam_fixed": {
                "rmse": _rmse(r27_fixed_errors) if r27_fixed_errors else None,
                "max_abs_error": max((abs(e) for e in r27_fixed_errors), default=None),
                "consensus_max_site_error": max(r27_fixed_site_max_errs, default=None),
                "abstention_rate": r27_abstains / n_trials,
                "false_confident_rate": r27_false_confident / n_trials,
                "ivw_exact_solve_rate": r27_ivw_solved / n_trials,
                "exact_sum_audit_max_naive_err": max(r27_sum_audit_naive_errs, default=None),
                "exact_sum_audit_max_comp_err": max(r27_sum_audit_comp_errs, default=None),
            },
        }

    return {
        "protocol_collider_trap_check": {
            "bad_adjust_z_c_status": collider_check["status"],
            "bad_adjust_z_c_reason": collider_check.get("reason"),
            "valid_adjust_z_status": good_check["status"],
        },
        "regimes": summary,
    }


def _bench_fn(fn, n_calls: int = 200) -> dict:
    times_ns: list[int] = []
    # Warmup
    last = fn()
    tracemalloc.start()
    for _ in range(n_calls):
        t0 = time.perf_counter_ns()
        last = fn()
        t1 = time.perf_counter_ns()
        times_ns.append(t1 - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    times_sorted = sorted(times_ns)
    p95_idx = min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))
    return {
        "calls": n_calls,
        "median_ns": int(statistics.median(times_sorted)),
        "p95_ns": int(times_sorted[p95_idx]),
        "peak_kib": round(peak_bytes / 1024.0, 3),
        "last": last,
    }


def run_paired_benchmarks(rng: random.Random) -> dict:
    # 1. Ramsey: ramsey.ramsey vs engine_improvements.ramsey_pruned (n=3..6)
    ramsey_by_n = {}
    for n in (3, 4, 5, 6):
        calls = 50  # 50 * 4 = 200 paired calls total across n=3..6
        prev_b = _bench_fn(lambda n=n: ramsey.ramsey({"nodes": n}), n_calls=calls)
        alph_b = _bench_fn(lambda n=n: engine_improvements.ramsey_pruned(n), n_calls=calls)
        ramsey_by_n[f"n={n}"] = {
            "preview_median_ns": prev_b["median_ns"],
            "preview_p95_ns": prev_b["p95_ns"],
            "preview_peak_kib": prev_b["peak_kib"],
            "preview_colourings_examined": prev_b["last"]["colourings_examined"],
            "alpha_median_ns": alph_b["median_ns"],
            "alpha_p95_ns": alph_b["p95_ns"],
            "alpha_peak_kib": alph_b["peak_kib"],
            "alpha_visited": alph_b["last"]["visited"],
            "speedup_median": round(prev_b["median_ns"] / max(1, alph_b["median_ns"]), 3),
        }

    # Also 200 paired calls cycling n in (3,4,5,6)
    idx_r = [0]
    def _prev_ramsey_cycle():
        n = 3 + (idx_r[0] % 4)
        idx_r[0] += 1
        return ramsey.ramsey({"nodes": n})

    idx_r2 = [0]
    def _alph_ramsey_cycle():
        n = 3 + (idx_r2[0] % 4)
        idx_r2[0] += 1
        return engine_improvements.ramsey_pruned(n)

    ramsey_200_prev = _bench_fn(_prev_ramsey_cycle, n_calls=200)
    ramsey_200_alph = _bench_fn(_alph_ramsey_cycle, n_calls=200)

    # 2. Consensus: push_sum (200 steps) vs alpha_solvers.consensus
    initial_vec = [float(i) + 1.5 for i in range(K_SITES)]
    ps_bench = _bench_fn(
        lambda: push_sum.push_sum({"initial": initial_vec, "edges": SITE_EDGES, "steps": 200}),
        n_calls=200,
    )
    cons_bench = _bench_fn(
        lambda: alpha_solvers.consensus(initial_vec, SITE_EDGES, budget=1000, tolerance=1e-6),
        n_calls=200,
    )
    # Topology gate check on disconnected graph
    disconnected_edges = [[0, 1], [1, 0], [2, 3]]
    topo_gate = alpha_solvers.consensus([1.0, 2.0, 3.0, 4.0], disconnected_edges, budget=200)

    # 3. Games: regret_matching vs exact_game_2x2 (2x2) and alpha_solvers.game (4x4)
    payoff_2x2 = [[3, -1], [-2, 4]]
    payoff_4x4 = [
        [2, -1, 0, 3],
        [-2, 4, -1, 1],
        [1, 0, 3, -2],
        [-1, 2, -3, 4],
    ]
    rm_2x2 = _bench_fn(
        lambda: regret_matching.regret({"payoffs": payoff_2x2, "steps": 500}),
        n_calls=200,
    )
    ex_2x2 = _bench_fn(
        lambda: alpha_solvers.exact_game_2x2(payoff_2x2),
        n_calls=200,
    )
    rm_4x4 = _bench_fn(
        lambda: regret_matching.regret({"payoffs": payoff_4x4, "steps": 500}),
        n_calls=200,
    )
    gm_4x4 = _bench_fn(
        lambda: alpha_solvers.game(payoff_4x4, budget=1000, tolerance="1/1000"),
        n_calls=200,
    )

    # 4. Causal: causal.estimate vs engine_improvements.stratified_diagnostics
    sample_rows, sample_groups = _gen_site_rows(
        rng, n_per_stratum=30, p_treat_z0=0.8, p_treat_z1=0.2, tau_z0=1.5, tau_z1=3.5, force_min_arm=5
    )
    causal_prev = _bench_fn(
        lambda: causal.estimate(CAUSAL_PROTOCOL, sample_rows),
        n_calls=200,
    )
    causal_alph = _bench_fn(
        lambda: engine_improvements.stratified_diagnostics(sample_groups),
        n_calls=200,
    )

    return {
        "ramsey_n3_to_6": {
            "paired_200_cycle": {
                "preview_median_ns": ramsey_200_prev["median_ns"],
                "preview_p95_ns": ramsey_200_prev["p95_ns"],
                "preview_peak_kib": ramsey_200_prev["peak_kib"],
                "alpha_median_ns": ramsey_200_alph["median_ns"],
                "alpha_p95_ns": ramsey_200_alph["p95_ns"],
                "alpha_peak_kib": ramsey_200_alph["peak_kib"],
                "speedup_median": round(ramsey_200_prev["median_ns"] / max(1, ramsey_200_alph["median_ns"]), 3),
            },
            "by_n": ramsey_by_n,
        },
        "consensus": {
            "preview_push_sum_200": {
                "median_ns": ps_bench["median_ns"],
                "p95_ns": ps_bench["p95_ns"],
                "peak_kib": ps_bench["peak_kib"],
                "steps": 200,
                "max_error": ps_bench["last"]["max_error"],
            },
            "alpha_consensus": {
                "median_ns": cons_bench["median_ns"],
                "p95_ns": cons_bench["p95_ns"],
                "peak_kib": cons_bench["peak_kib"],
                "iterations": cons_bench["last"]["iterations"],
                "status": cons_bench["last"]["status"],
            },
            "topology_gate_disconnected": {
                "status": topo_gate["status"],
                "reason": topo_gate.get("reason"),
            },
            "speedup_median": round(ps_bench["median_ns"] / max(1, cons_bench["median_ns"]), 3),
        },
        "games_2x2": {
            "preview_regret_500": {
                "median_ns": rm_2x2["median_ns"],
                "p95_ns": rm_2x2["p95_ns"],
                "peak_kib": rm_2x2["peak_kib"],
                "duality_gap": rm_2x2["last"]["duality_gap"],
            },
            "alpha_exact_game_2x2": {
                "median_ns": ex_2x2["median_ns"],
                "p95_ns": ex_2x2["p95_ns"],
                "peak_kib": ex_2x2["peak_kib"],
                "gap_exact": ex_2x2["last"]["gap_exact"],
            },
            "speedup_median": round(rm_2x2["median_ns"] / max(1, ex_2x2["median_ns"]), 3),
        },
        "games_4x4": {
            "preview_regret_500": {
                "median_ns": rm_4x4["median_ns"],
                "p95_ns": rm_4x4["p95_ns"],
                "peak_kib": rm_4x4["peak_kib"],
                "duality_gap": rm_4x4["last"]["duality_gap"],
            },
            "alpha_game": {
                "median_ns": gm_4x4["median_ns"],
                "p95_ns": gm_4x4["p95_ns"],
                "peak_kib": gm_4x4["peak_kib"],
                "iterations": gm_4x4["last"]["iterations"],
                "status": gm_4x4["last"]["status"],
            },
            "speedup_median": round(rm_4x4["median_ns"] / max(1, gm_4x4["median_ns"]), 3),
        },
        "causal": {
            "preview_estimate": {
                "median_ns": causal_prev["median_ns"],
                "p95_ns": causal_prev["p95_ns"],
                "peak_kib": causal_prev["peak_kib"],
            },
            "alpha_stratified_diagnostics": {
                "median_ns": causal_alph["median_ns"],
                "p95_ns": causal_alph["p95_ns"],
                "peak_kib": causal_alph["peak_kib"],
            },
            "speedup_median": round(causal_prev["median_ns"] / max(1, causal_alph["median_ns"]), 3),
        },
    }


def main() -> int:
    rng = random.Random(SEED)
    investigation = run_causal_investigation(rng)
    benchmarks = run_paired_benchmarks(rng)

    payload = {
        "track": "V2 Track C Multi-Engine Lab #1618",
        "upstream_commit": "a548f9678b13e669c885eb9cca4d0e007c498296",
        "seed": SEED,
        "python_version": sys.version.split()[0],
        "k_sites": K_SITES,
        "scientific_investigation": investigation,
        "paired_benchmarks": benchmarks,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[Track C] Wrote {OUTPUT_PATH} on Python {payload['python_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
