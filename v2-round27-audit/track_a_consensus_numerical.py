"""
Track A: V2 Consensus & Numerical Underflow Audit
DartLab Genome POIDH #1617 V2 Addendum (Round 27)
Seed: 20261219

Independent exact `fractions.Fraction` push-sum Markov simulator and
4-experiment audit covering:
  Exp 1: Pre-scaling binary64 absorption & false "converged" certificate
  Exp 2: Scale-masked premature stopping on large true means
  Exp 3: Strongly-connected weight underflow & subnormal degradation stress
  Exp 4: `numerical_audit.py` diagnostic blind spots & verified negative results
"""

from __future__ import annotations

from fractions import Fraction
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import tracemalloc
from typing import Any


SEED = 20261219
DBL_MIN_NORMAL = 2.2250738585072014e-308
DBL_MIN_SUBNORMAL = 5e-324  # 2**-1074
WEIGHT_UNDERFLOW_GUARD = 1e-280

DEFAULT_UPSTREAM = Path(
    r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-v2\upstream"
)
FALLBACK_V1_ROOT = Path(
    r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-1617"
)
OUTPUT_JSON = Path(__file__).resolve().parent / "track_a_results.json"


def _resolve_upstream() -> Path:
    env_val = os.environ.get("DARTLAB_UPSTREAM")
    if env_val:
        p = Path(env_val)
        if p.exists():
            return p
    return DEFAULT_UPSTREAM


def _load_module(module_name: str, file_path: Path, extra_sys_paths: list[Path] | None = None):
    """Load a module via importlib with scoped sys.path restoration."""
    saved_path = list(sys.path)
    try:
        if extra_sys_paths:
            for p in reversed(extra_sys_paths):
                p_str = str(p)
                if p_str not in sys.path:
                    sys.path.insert(0, p_str)
        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load spec for {module_name} from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved_path


def load_tested_engines(upstream_root: Path) -> dict[str, Any]:
    """Load all tested upstream engines with isolated importlib + scoped sys.path."""
    math_dir = upstream_root / "engines" / "math-research-preview"
    six_dir = upstream_root / "engines" / "six-engine-preview"
    if not (six_dir / "push_sum.py").exists():
        six_dir = FALLBACK_V1_ROOT / "engines" / "six-engine-preview"

    return {
        "upstream_root": str(upstream_root),
        "push_sum": _load_module("v2_audit_push_sum", six_dir / "push_sum.py"),
        "numerical_audit": _load_module(
            "v2_audit_numerical_audit", math_dir / "numerical_audit.py"
        ),
        "certified_solvers": _load_module(
            "v2_audit_certified_solvers", math_dir / "certified_solvers.py"
        ),
        "continuous_solvers": _load_module(
            "v2_audit_continuous_solvers",
            math_dir / "continuous_solvers.py",
            extra_sys_paths=[math_dir],
        ),
        "alpha_solvers": _load_module(
            "v2_audit_alpha_solvers",
            math_dir / "alpha_solvers.py",
            extra_sys_paths=[math_dir],
        ),
    }


def _safe_float(f: Fraction) -> float | None:
    """Convert a Fraction to float without OverflowError on >1024-bit components."""
    if f == 0:
        return 0.0
    sign = -1.0 if f < 0 else 1.0
    num = abs(f.numerator)
    den = f.denominator
    shift = num.bit_length() - den.bit_length()
    if -900 <= shift <= 900:
        try:
            return float(f)
        except OverflowError:
            pass
    # Rescale into [0.5, 2.0) then ldexp
    if shift > 0:
        den_scaled = den << shift
        ratio = num / den_scaled if den_scaled.bit_length() <= 1000 else (num >> (num.bit_length() - 53)) / (den_scaled >> (num.bit_length() - 53))
    else:
        num_scaled = num << (-shift)
        ratio = num_scaled / den if num_scaled.bit_length() <= 1000 else (num_scaled >> (den.bit_length() - 53)) / (den >> (den.bit_length() - 53))
    try:
        return sign * math.ldexp(ratio, shift)
    except OverflowError:
        return None


def _safe_frac_str(f: Fraction) -> str:
    """Return str(f) safely even when numerator/denominator exceed int_max_str_digits."""
    if max(abs(f.numerator).bit_length(), f.denominator.bit_length()) > 12000:
        return (
            f"ExactFraction(num_bits={abs(f.numerator).bit_length()}, "
            f"den_bits={f.denominator.bit_length()}, approx={_safe_float(f)!r})"
        )
    return str(f)


def exact_push_sum(
    initial: list[int | float],
    edges: list[list[int]],
    steps: int,
    *,
    stop_mean_rel_tol: Fraction | None = None,
) -> dict[str, Any]:
    """
    Independent exact `fractions.Fraction` push-sum Markov simulator.
    Uses exact common-denominator integer recurrence over lcm(out_degrees)
    and converts to Fraction, with zero shared code with tested engines.
    """
    n = len(initial)
    out: list[set[int]] = [{i} for i in range(n)]
    for u, v in edges:
        out[u].add(v)
    out_sorted = [sorted(nbrs) for nbrs in out]
    degrees = [len(nbrs) for nbrs in out_sorted]
    lcm_deg = math.lcm(*degrees)
    mults = [lcm_deg // d for d in degrees]

    x_init = [Fraction(val) for val in initial]
    base_den = math.lcm(*(f.denominator for f in x_init))
    x_num = [f.numerator * (base_den // f.denominator) for f in x_init]
    w_num = [base_den for _ in range(n)]
    den = base_den

    initial_mass = sum(x_init, Fraction(0))
    exact_mean = initial_mass / n

    converged_step: int | None = None
    final_estimates: list[Fraction] = [Fraction(x_num[i], w_num[i]) for i in range(n)]
    steps_run = 0

    for k in range(1, steps + 1):
        nx = [0 for _ in range(n)]
        nw = [0 for _ in range(n)]
        for i in range(n):
            m_i = mults[i]
            x_share = x_num[i] * m_i
            w_share = w_num[i] * m_i
            for j in out_sorted[i]:
                nx[j] += x_share
                nw[j] += w_share
        x_num, w_num = nx, nw
        den *= lcm_deg
        steps_run = k

        if stop_mean_rel_tol is not None and exact_mean != 0:
            final_estimates = [Fraction(x_num[i], w_num[i]) for i in range(n)]
            rel_err = max(abs(est - exact_mean) for est in final_estimates) / abs(exact_mean)
            if rel_err <= stop_mean_rel_tol:
                converged_step = k
                break

    final_estimates = [Fraction(x_num[i], w_num[i]) for i in range(n)]
    mass_after = Fraction(sum(x_num), den)
    weight_after = Fraction(sum(w_num), den)
    min_w = Fraction(min(w_num), den)
    max_abs_err = max(abs(est - exact_mean) for est in final_estimates)
    mean_rel_err = (
        max_abs_err / abs(exact_mean) if exact_mean != 0 else Fraction(0)
    )

    return {
        "steps_run": steps_run,
        "converged_step": converged_step,
        "exact_mean": _safe_frac_str(exact_mean),
        "exact_mean_float": _safe_float(exact_mean),
        "initial_mass": _safe_frac_str(initial_mass),
        "mass_after": _safe_frac_str(mass_after),
        "mass_conservation_error": str(abs(mass_after - initial_mass)),
        "weight_conservation_error": str(abs(weight_after - n)),
        "min_w_exact": _safe_frac_str(min_w),
        "min_w_exact_float": _safe_float(min_w),
        "w_all_positive": min_w > 0,
        "estimates_float": [_safe_float(est) for est in final_estimates],
        "max_abs_error_float": _safe_float(max_abs_err),
        "mean_rel_error_float": _safe_float(mean_rel_err),
    }


def _run_with_telemetry(fn) -> tuple[Any, dict[str, int | float]]:
    tracemalloc.reset_peak()
    t0 = time.perf_counter_ns()
    result = fn()
    t1 = time.perf_counter_ns()
    _, peak_bytes = tracemalloc.get_traced_memory()
    return result, {
        "elapsed_ns": t1 - t0,
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
        "peak_traced_bytes": peak_bytes,
    }


def run_exp1(engines: dict[str, Any]) -> dict[str, Any]:
    """
    Exp 1: Pre-Scaling Binary64 Absorption & False "converged" Certificate
    in Round 19-24 Compensated Consensus.
    """
    edges = [[0, 1], [1, 2], [2, 0]]
    initial = [1e9, -1e9, 1e-9]
    scale = max(map(abs, initial))
    initial_mass_scaled = math.fsum(v / scale for v in initial)

    exact_binary_mean = sum(Fraction(v) for v in initial) / len(initial)
    exact_decimal_mean = Fraction("1e-9") / 3

    solvers_out: dict[str, Any] = {}
    for name, fn in [
        ("certified_solvers.adaptive_consensus", engines["certified_solvers"].adaptive_consensus),
        ("continuous_solvers.consensus", engines["continuous_solvers"].consensus),
        ("alpha_solvers.consensus", engines["alpha_solvers"].consensus),
    ]:
        res = fn(list(initial), edges)
        ests = res["estimates"]
        rel_err_vs_binary_mean = float(
            max(abs(Fraction(e) - exact_binary_mean) for e in ests) / abs(exact_binary_mean)
        )
        rel_err_vs_decimal_mean = float(
            max(abs(Fraction(e) - exact_decimal_mean) for e in ests) / abs(exact_decimal_mean)
        )
        # Reconstruct scaled_mass_error relative to initial_mass_scaled
        scaled_mass_err = res.get("scaled_mass_error")
        rel_mass_wipeout = (
            scaled_mass_err / abs(initial_mass_scaled)
            if scaled_mass_err is not None
            else None
        )
        solvers_out[name] = {
            "status": res["status"],
            "iterations": res["iterations"],
            "estimates": ests,
            "normalized_error_exact": res["normalized_error_exact"],
            "normalized_error_float": float(Fraction(res["normalized_error_exact"])),
            "scaled_mass_error": scaled_mass_err,
            "relative_total_mass_wipeout": rel_mass_wipeout,
            "relative_error_vs_exact_binary_mean": rel_err_vs_binary_mean,
            "relative_error_vs_exact_decimal_mean": rel_err_vs_decimal_mean,
        }

    max_iters = max(v["iterations"] for v in solvers_out.values())
    alpha_tight = engines["alpha_solvers"].consensus(
        list(initial), edges, budget=1000, tolerance=1e-15
    )
    exact_at_iters = exact_push_sum(initial, edges, max_iters)
    exact_at_30 = exact_push_sum(initial, edges, 30)

    return {
        "description": "Pre-scaling binary64 absorption and false converged certificate on 3-cycle",
        "edges": edges,
        "initial": initial,
        "scale": scale,
        "scaled_initial_step0": [v / scale for v in initial],
        "step1_absorption_check": (0.5 + 0.5 * (1e-9 / scale)) == 0.5,
        "initial_mass_scaled_fsum": initial_mass_scaled,
        "exact_binary_mean": str(exact_binary_mean),
        "exact_binary_mean_float": float(exact_binary_mean),
        "exact_decimal_mean": str(exact_decimal_mean),
        "exact_decimal_mean_float": float(exact_decimal_mean),
        "solvers": solvers_out,
        "alpha_tight_tol_1e_15": {
            "status": alpha_tight["status"],
            "iterations": alpha_tight["iterations"],
            "estimates": alpha_tight["estimates"],
            "normalized_error_exact": alpha_tight["normalized_error_exact"],
            "normalized_error_float": float(Fraction(alpha_tight["normalized_error_exact"])),
            "scaled_mass_error": alpha_tight["scaled_mass_error"],
            "relative_total_mass_wipeout": alpha_tight["scaled_mass_error"] / abs(initial_mass_scaled),
        },
        "exact_fraction_at_solver_iters": exact_at_iters,
        "exact_fraction_at_30_steps": exact_at_30,
    }


def run_exp2(engines: dict[str, Any]) -> dict[str, Any]:
    """
    Exp 2: Scale-Masked Premature Stopping on Large True Means (O(10..500)).
    """
    n = 10
    edges = [[i, (i + 1) % n] for i in range(n)]
    initial = [1e9, -1e9 + 500.0] + [0.0] * (n - 2)
    tolerance = 1e-6
    scale = max(map(abs, initial))
    effective_abs_threshold = tolerance * scale
    exact_mean = sum(Fraction(v) for v in initial) / n  # Fraction(50)

    solvers_out: dict[str, Any] = {}
    for name, fn in [
        ("certified_solvers.adaptive_consensus", engines["certified_solvers"].adaptive_consensus),
        ("continuous_solvers.consensus", engines["continuous_solvers"].consensus),
        ("alpha_solvers.consensus", engines["alpha_solvers"].consensus),
    ]:
        res = fn(list(initial), edges, budget=1000, tolerance=tolerance) if "adaptive" not in name else fn(list(initial), edges, max_steps=1000, tolerance=tolerance)
        ests = res["estimates"]
        max_abs_err = max(abs(e - float(exact_mean)) for e in ests)
        mean_rel_err = max_abs_err / abs(float(exact_mean))
        solvers_out[name] = {
            "status": res["status"],
            "iterations": res["iterations"],
            "estimates": ests,
            "min_estimate": min(ests),
            "max_estimate": max(ests),
            "has_negative_estimate": any(e < 0.0 for e in ests),
            "normalized_error_exact": res["normalized_error_exact"],
            "max_abs_error_vs_50": max_abs_err,
            "mean_relative_error_vs_50": mean_rel_err,
        }

    # Independent exact Fraction simulation stopping on mean-relative error <= 1e-6
    exact_mean_rel = exact_push_sum(
        initial, edges, 1000, stop_mean_rel_tol=Fraction(1, 10**6)
    )
    # Also exact Fraction snapshot at the solver's early stopping iteration
    early_iter = solvers_out["alpha_solvers.consensus"]["iterations"]
    exact_at_early = exact_push_sum(initial, edges, early_iter)

    return {
        "description": "Scale-masked premature stopping on 10-cycle with exact mean +50.0",
        "n": n,
        "edges": edges,
        "initial": initial,
        "scale": scale,
        "tolerance": tolerance,
        "effective_abs_threshold_tolerance_x_scale": effective_abs_threshold,
        "exact_mean": str(exact_mean),
        "exact_mean_float": float(exact_mean),
        "solvers": solvers_out,
        "exact_fraction_at_early_stop_iter": exact_at_early,
        "exact_fraction_mean_relative_stopping": exact_mean_rel,
    }


def _build_fanout_funnel_graph(n: int) -> list[list[int]]:
    """
    Strongly-connected asymmetric fan-out + funnel-return graph on n nodes:
    - Spine: 0 -> 1 -> 2 -> ... -> n-1 -> 0
    - Fan-out back-edges: each node i (0..n-2) connects to all earlier nodes 0..i-1
      so out_deg(i) = i + 2 (no forward shortcuts past i+1).
    - Node n-1 connects to 0 (and self-loop), keeping the graph strongly connected.
    """
    edges: list[list[int]] = []
    for i in range(n - 1):
        edges.append([i, i + 1])
        for j in range(i):
            edges.append([i, j])
    edges.append([n - 1, 0])
    return edges


def _run_raw_push_sum_weights(n: int, edges: list[list[int]], steps: int) -> dict[str, Any]:
    """
    Mirror alpha_solvers.consensus weight evolution without the n<=128 / edges<=4096 cap
    to locate the exact n threshold where min(w) enters subnormal (<DBL_MIN_NORMAL)
    and triggers weight_underflow (<1e-280).
    """
    out: list[set[int]] = [{i} for i in range(n)]
    for i, j in edges:
        out[i].add(j)
    incoming: list[list[int]] = [[] for _ in range(n)]
    for i, ns in enumerate(out):
        for j in sorted(ns):
            incoming[j].append(i)

    w = [1.0] * n
    first_subnormal_step: int | None = None
    first_underflow_step: int | None = None
    min_w_seen = 1.0

    for k in range(1, steps + 1):
        ws = [v / len(out[i]) for i, v in enumerate(w)]
        w = [math.fsum(ws[i] for i in ids) for ids in incoming]
        cur_min = min(w)
        if cur_min < min_w_seen:
            min_w_seen = cur_min
        if first_subnormal_step is None and 0.0 < cur_min < DBL_MIN_NORMAL:
            first_subnormal_step = k
        if first_underflow_step is None and cur_min < WEIGHT_UNDERFLOW_GUARD:
            first_underflow_step = k
        if first_subnormal_step is not None and first_underflow_step is not None:
            # Continue a few more steps or stop once both thresholds are observed
            if k >= max(first_subnormal_step, first_underflow_step) + 5:
                break

    return {
        "n": n,
        "edge_count": len(edges),
        "steps_executed": k,
        "min_w_final": min(w),
        "min_w_seen": min_w_seen,
        "entered_subnormal": first_subnormal_step is not None,
        "first_subnormal_step": first_subnormal_step,
        "triggered_weight_underflow_1e_280": first_underflow_step is not None,
        "first_underflow_step": first_underflow_step,
    }


def run_exp3(engines: dict[str, Any]) -> dict[str, Any]:
    """
    Exp 3: Strongly-Connected Weight Underflow & Subnormal Degradation Stress.
    """
    alpha_consensus = engines["alpha_solvers"].consensus
    push_sum_fn = engines["push_sum"].push_sum

    # Part A: Within n <= 128, budget <= 1000 (edge-budget <= 4096).
    # For _build_fanout_funnel_graph(n), edge count = n*(n-1)/2 + 1.
    # Max n with edges <= 4096 is n = 90 (edges = 4006 <= 4096).
    # Also test a 128-node fan-out + spine within edges <= 4096:
    # 32-node fan-out pool (0..31) + 96-node spine (32..127), each spine node -> 0..31 and i+1.
    edges_90 = _build_fanout_funnel_graph(90)
    init_90 = [float(i + 1) for i in range(90)]
    alpha_90 = alpha_consensus(init_90, edges_90, budget=1000, tolerance=1e-12)
    raw_90 = _run_raw_push_sum_weights(90, edges_90, 1000)

    # 128-node strongly connected fan-out + spine within 4096 edges:
    # Nodes 0..30 (31 nodes) form a ring; spine nodes 31..127 connect to 0..30 + next.
    edges_128: list[list[int]] = [[i, (i + 1) % 31] for i in range(31)]
    edges_128.append([0, 31])
    for i in range(31, 127):
        edges_128.append([i, i + 1])
        for j in range(31):
            edges_128.append([i, j])
    edges_128.append([127, 0])
    init_128 = [float(i + 1) for i in range(128)]
    alpha_128 = alpha_consensus(init_128, edges_128, budget=1000, tolerance=1e-12)
    raw_128 = _run_raw_push_sum_weights(128, edges_128, 1000)

    # Part B: Sweep n across 128..180 on _build_fanout_funnel_graph(n) (unconstrained by n<=128 cap)
    # to find exact thresholds for weight_underflow (<1e-280) and subnormal (<2.225e-308).
    sweep_results = []
    threshold_underflow_n: int | None = None
    threshold_subnormal_n: int | None = None
    for n_test in [128, 140, 155, 158, 159, 160, 165, 170, 171, 172, 175]:
        g_edges = _build_fanout_funnel_graph(n_test)
        res = _run_raw_push_sum_weights(n_test, g_edges, 1000)
        sweep_results.append(res)
        if threshold_underflow_n is None and res["triggered_weight_underflow_1e_280"]:
            threshold_underflow_n = n_test
        if threshold_subnormal_n is None and res["entered_subnormal"]:
            threshold_subnormal_n = n_test

    # Exact Fraction check at threshold_subnormal_n (proving w_exact > 0 and rational convergence)
    exact_at_threshold = None
    if threshold_subnormal_n is not None:
        t_edges = _build_fanout_funnel_graph(threshold_subnormal_n)
        t_init = [1] * threshold_subnormal_n
        # Run exact_push_sum for 200 steps (enough to pass the underflow step)
        exact_at_threshold = exact_push_sum(t_init, t_edges, 200)

    # Part C: Subnormal initial vectors
    edges_3 = [[0, 1], [1, 2], [2, 0]]
    subnormal_uniform = [DBL_MIN_SUBNORMAL, DBL_MIN_SUBNORMAL, 0.0]
    subnormal_mixed = [1.0, -1.0, DBL_MIN_SUBNORMAL]

    v1_uniform = push_sum_fn({"initial": list(subnormal_uniform), "edges": edges_3, "steps": 10})
    v1_uniform_step1 = push_sum_fn({"initial": list(subnormal_uniform), "edges": edges_3, "steps": 1})
    alpha_uniform = alpha_consensus(list(subnormal_uniform), edges_3, budget=1000, tolerance=1e-6)
    alpha_mixed = alpha_consensus(list(subnormal_mixed), edges_3, budget=1000, tolerance=1e-6)

    exact_subnormal_uniform = exact_push_sum(subnormal_uniform, edges_3, 10)
    exact_subnormal_mixed = exact_push_sum(subnormal_mixed, edges_3, alpha_mixed["iterations"])

    return {
        "description": "Strongly-connected weight underflow, n<=128 mathematical lower bound, and subnormal initial vectors",
        "within_engine_caps_n_le_128": {
            "mathematical_lower_bound_n128": 128.0 * (1.0 / 128.0) ** 128,
            "n90_funnel": {
                "edge_count": len(edges_90),
                "alpha_status": alpha_90["status"],
                "alpha_iterations": alpha_90["iterations"],
                "min_w_seen": raw_90["min_w_seen"],
                "triggered_weight_underflow": raw_90["triggered_weight_underflow_1e_280"],
            },
            "n128_fanout31_spine97": {
                "edge_count": len(edges_128),
                "alpha_status": alpha_128["status"],
                "alpha_iterations": alpha_128["iterations"],
                "min_w_seen": raw_128["min_w_seen"],
                "triggered_weight_underflow": raw_128["triggered_weight_underflow_1e_280"],
            },
        },
        "unconstrained_n_sweep": {
            "threshold_weight_underflow_1e_280_n": threshold_underflow_n,
            "threshold_subnormal_2_225e_308_n": threshold_subnormal_n,
            "sweep": sweep_results,
            "exact_fraction_at_subnormal_threshold": exact_at_threshold,
        },
        "subnormal_initial_vectors": {
            "uniform_input": subnormal_uniform,
            "v1_push_sum_step1": v1_uniform_step1,
            "v1_push_sum_step10": v1_uniform,
            "alpha_consensus_uniform": alpha_uniform,
            "exact_fraction_uniform_step10": exact_subnormal_uniform,
            "mixed_input": subnormal_mixed,
            "alpha_consensus_mixed": alpha_mixed,
            "exact_fraction_mixed": exact_subnormal_mixed,
        },
    }


def run_exp4(engines: dict[str, Any]) -> dict[str, Any]:
    """
    Exp 4: `numerical_audit.py` Diagnostic Blind Spots + Verified Negative Results.
    """
    na = engines["numerical_audit"]

    # 1. product_audit subnormal blind spot
    subnormal_cases = []
    for a, b in [(1.5e-200, 4.9e-124), (1.5e-200, 5e-124)]:
        res = na.product_audit(a, b)
        exact_prod = Fraction.from_float(a) * Fraction.from_float(b)
        val = res["value"]
        rel_err = float(abs(Fraction.from_float(val) - exact_prod) / abs(exact_prod))
        subnormal_cases.append(
            {
                "a": a,
                "b": b,
                "product_audit_result": res,
                "is_subnormal": 0.0 < abs(val) < DBL_MIN_NORMAL,
                "relative_error": rel_err,
            }
        )

    # 2. exact_sum_audit intermediate overflow vs true range overflow
    recoverable_vec = [1e308, 1e308, -1e308]
    reordered_vec = [1e308, -1e308, 1e308]
    true_overflow_vec = [1.7976931348623157e308, 1.7976931348623157e308, -1e307]

    sum_recoverable = na.exact_sum_audit(recoverable_vec)
    sum_reordered = na.exact_sum_audit(reordered_vec)
    sum_true_overflow = na.exact_sum_audit(true_overflow_vec)

    # 3. Verified negative result: 500 random normal float vectors
    rng = random.Random(SEED)
    num_trials = 500
    exact_matches = 0
    for _ in range(num_trials):
        length = rng.randint(5, 40)
        vec = [rng.uniform(-1e6, 1e6) for _ in range(length)]
        audit_res = na.exact_sum_audit(vec)
        indep_exact = sum((Fraction.from_float(x) for x in vec), Fraction(0))
        if audit_res["exact_binary_input_sum"] == str(indep_exact):
            exact_matches += 1

    return {
        "description": "numerical_audit.py subnormal product blind spot, intermediate vs true sum overflow, and 500-trial negative check",
        "product_audit_subnormal_blind_spot": subnormal_cases,
        "exact_sum_audit_overflow_contrast": {
            "recoverable_intermediate_overflow": {
                "values": recoverable_vec,
                "result": sum_recoverable,
                "exact_sum_within_dbl_max": abs(Fraction(sum_recoverable["exact_binary_input_sum"])) <= Fraction.from_float(1.7976931348623157e308),
            },
            "reordered_same_values": {
                "values": reordered_vec,
                "result": sum_reordered,
            },
            "true_range_overflow": {
                "values": true_overflow_vec,
                "result": sum_true_overflow,
                "exact_sum_exceeds_dbl_max": abs(Fraction(sum_true_overflow["exact_binary_input_sum"])) > Fraction.from_float(1.7976931348623157e308),
            },
        },
        "negative_result_500_random_normal_vectors": {
            "trials": num_trials,
            "exact_matches": exact_matches,
            "agreement_rate": exact_matches / num_trials,
        },
    }


def main() -> int:
    upstream_root = _resolve_upstream()
    engines = load_tested_engines(upstream_root)

    tracemalloc.start()
    t_total_start = time.perf_counter_ns()

    exp1, tel1 = _run_with_telemetry(lambda: run_exp1(engines))
    exp2, tel2 = _run_with_telemetry(lambda: run_exp2(engines))
    exp3, tel3 = _run_with_telemetry(lambda: run_exp3(engines))
    exp4, tel4 = _run_with_telemetry(lambda: run_exp4(engines))

    t_total_end = time.perf_counter_ns()
    _, total_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "metadata": {
            "track": "Track A - V2 Track A Consensus & Underflow",
            "seed": SEED,
            "python_version": sys.version,
            "platform": sys.platform,
            "upstream_root": str(upstream_root),
            "total_elapsed_ns": t_total_end - t_total_start,
            "total_elapsed_ms": round((t_total_end - t_total_start) / 1e6, 3),
            "total_peak_traced_bytes": total_peak_bytes,
        },
        "telemetry": {
            "exp1": tel1,
            "exp2": tel2,
            "exp3": tel3,
            "exp4": tel4,
        },
        "exp1_prescaling_absorption": exp1,
        "exp2_scale_masked_premature_stopping": exp2,
        "exp3_weight_underflow_and_subnormals": exp3,
        "exp4_numerical_audit_blind_spots": exp4,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON} successfully in {report['metadata']['total_elapsed_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
