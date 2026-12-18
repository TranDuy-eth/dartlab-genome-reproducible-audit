"""Track 4: M/M/1 Queueing Conditioning + Spec-to-Code & Repo Audit.

Reproducible computational experiments on engines/six-engine-preview/queue_mm1.py
and audit_replay.py against API.md and AGENTS.md.
"""

from collections import OrderedDict
from decimal import Decimal, getcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

getcontext().prec = 60

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engines" / "six-engine-preview"
sys.path.insert(0, str(ENGINE_DIR))

from queue_mm1 import queue  # noqa: E402


def exact_mm1_fraction(a_frac: Fraction, m_frac: Fraction) -> dict:
    rho = a_frac / m_frac
    stable = a_frac < m_frac
    if stable:
        diff = m_frac - a_frac
        wq = rho / diff
        ws = Fraction(1, 1) / diff
        return {
            "utilization": float(rho),
            "stable": True,
            "mean_wait_queue": float(wq),
            "mean_system_time": float(ws),
        }
    return {
        "utilization": float(rho),
        "stable": False,
        "mean_wait_queue": None,
        "mean_system_time": None,
    }


def rel_err(obs, ref):
    if obs is None or ref is None:
        return None
    if ref == 0:
        return 0.0 if obs == 0 else float("inf")
    return abs(obs - ref) / abs(ref)


def run_env_and_replay():
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    replay_out = subprocess.check_output(
        [sys.executable, "audit_replay.py"], cwd=ENGINE_DIR, text=True
    )
    examples_out = subprocess.check_output(
        [sys.executable, "examples.py"], cwd=ENGINE_DIR, text=True
    )
    examples_canonical = json.dumps(
        json.loads(examples_out), sort_keys=True, allow_nan=False
    ).encode()
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "git_head": git_head,
        "audit_replay": json.loads(replay_out),
        "examples_sha256": hashlib.sha256(examples_canonical).hexdigest(),
    }


def exp1_near_critical_heavy_traffic():
    epsilons = ["1e-3", "1e-6", "1e-9", "1e-12", "1e-15", "1e-16", "5e-17"]
    cases = []
    for base_m_str in ("1", "1000000000"):
        m_dec = Decimal(base_m_str)
        m_flt = float(m_dec)
        for eps_str in epsilons:
            eps_dec = Decimal(eps_str)
            a_dec = m_dec * (Decimal(1) - eps_dec)
            a_flt = float(a_dec)

            # Analytical ideal values for a = m*(1 - eps)
            rho_ideal = Decimal(1) - eps_dec
            diff_ideal = m_dec * eps_dec
            ws_ideal = Decimal(1) / diff_ideal
            wq_ideal = rho_ideal / diff_ideal

            # Exact rational values for the actual float64 inputs (a_flt, m_flt)
            ref_flt = exact_mm1_fraction(Fraction(a_flt), Fraction(m_flt))

            obs = queue({"arrival_rate": a_flt, "service_rate": m_flt})

            cases.append({
                "service_rate": m_flt,
                "eps_target": float(eps_str),
                "arrival_rate_float": a_flt,
                "m_minus_a_float": m_flt - a_flt,
                "observed": obs,
                "ideal_analytical": {
                    "utilization": float(rho_ideal),
                    "stable": True,
                    "mean_wait_queue": float(wq_ideal),
                    "mean_system_time": float(ws_ideal),
                },
                "exact_on_float_inputs": ref_flt,
                "rel_err_ws_vs_ideal": rel_err(obs["mean_system_time"], float(ws_ideal)),
                "rel_err_wq_vs_ideal": rel_err(obs["mean_wait_queue"], float(wq_ideal)),
                "rel_err_ws_vs_exact_float": rel_err(
                    obs["mean_system_time"], ref_flt["mean_system_time"]
                ),
                "stability_mismatch_vs_ideal": obs["stable"] is not True,
                "stability_mismatch_vs_exact_float": obs["stable"] != ref_flt["stable"],
            })
    return cases


def exp2_stability_boundary_and_rounding():
    # Search for exact float64 pairs (a, m) with a < m strictly yet a / m == 1.0
    false_unstable_examples = []
    for m_val in (1.0, 1.5, 3.0, 7.0, 10.0, 1e6, 1e9):
        a_val = math.nextafter(m_val, 0.0)
        # Check up to 3 ULPs below m_val
        cur = a_val
        for ulp_step in range(1, 5):
            if cur < m_val and (cur / m_val) == 1.0:
                obs = queue({"arrival_rate": cur, "service_rate": m_val})
                ref = exact_mm1_fraction(Fraction(cur), Fraction(m_val))
                false_unstable_examples.append({
                    "service_rate": m_val,
                    "arrival_rate": cur,
                    "ulp_below_m": ulp_step,
                    "exact_m_minus_a": float(Fraction(m_val) - Fraction(cur)),
                    "float_a_div_m": cur / m_val,
                    "observed": obs,
                    "exact_on_float_inputs": ref,
                })
            cur = math.nextafter(cur, 0.0)

    boundary_cases = []
    for a_val, m_val, label in [
        (0.0, 1e-9, "zero_arrival_min_service"),
        (1.0, 1.0, "rho_eq_1_unit"),
        (1e-9, 1e-9, "rho_eq_1_min"),
        (1e9, 1e9, "rho_eq_1_max"),
        (1e9, 1e-9, "max_rho_1e18"),
        (2.0, 1.0, "rho_eq_2"),
    ]:
        obs = queue({"arrival_rate": a_val, "service_rate": m_val})
        ref = exact_mm1_fraction(Fraction(a_val), Fraction(m_val))
        boundary_cases.append({
            "label": label,
            "arrival_rate": a_val,
            "service_rate": m_val,
            "observed": obs,
            "exact_on_float_inputs": ref,
        })

    return {
        "false_unstable_when_a_lt_m": false_unstable_examples,
        "boundary_cases": boundary_cases,
    }


def exp3_extreme_ratios():
    test_pairs = [
        ("extreme_low_rho", 1e-9, 1e9),
        ("near_crit_high_scale_service_1e9_plus_1e-6", 1e9, 1e9 + 1e-6),
        ("near_crit_high_scale_arrival_1e9_minus_1e-6", 1e9 - 1e-6, 1e9),
        ("near_crit_high_scale_arrival_1e9_minus_1e-7", 1e9 - 1e-7, 1e9),
        ("near_crit_high_scale_arrival_1e9_minus_1e-8_rounds_to_1e9", 1e9 - 1e-8, 1e9),
        ("near_crit_min_scale", 1e-9 - 1e-24, 1e-9),
    ]
    results = []
    for label, a_val, m_val in test_pairs:
        try:
            obs = queue({"arrival_rate": a_val, "service_rate": m_val})
            ref = exact_mm1_fraction(Fraction(a_val), Fraction(m_val))
            results.append({
                "label": label,
                "status": "OK",
                "arrival_rate": a_val,
                "service_rate": m_val,
                "a_lt_m": a_val < m_val,
                "m_minus_a": m_val - a_val,
                "observed": obs,
                "exact_on_float_inputs": ref,
                "rel_err_ws": rel_err(obs["mean_system_time"], ref["mean_system_time"]),
                "rel_err_wq": rel_err(obs["mean_wait_queue"], ref["mean_wait_queue"]),
            })
        except Exception as exc:
            results.append({
                "label": label,
                "status": "RAISED",
                "arrival_rate": a_val,
                "service_rate": m_val,
                "exception_type": type(exc).__name__,
                "exception_msg": str(exc),
            })
    return results


def exp4_input_validation():
    probes = [
        ("bool_arrival_True", {"arrival_rate": True, "service_rate": 2}),
        ("bool_service_False", {"arrival_rate": 1, "service_rate": False}),
        ("nan_arrival", {"arrival_rate": float("nan"), "service_rate": 2}),
        ("inf_arrival", {"arrival_rate": float("inf"), "service_rate": 2}),
        ("neg_inf_service", {"arrival_rate": 1, "service_rate": float("-inf")}),
        ("neg_zero_arrival", {"arrival_rate": -0.0, "service_rate": 2.0}),
        ("neg_tiny_arrival", {"arrival_rate": -1e-18, "service_rate": 2.0}),
        ("service_zero", {"arrival_rate": 0.0, "service_rate": 0.0}),
        ("service_below_1e-9", {"arrival_rate": 0.0, "service_rate": 9.99999999e-10}),
        ("arrival_above_1e9", {"arrival_rate": 1e9 + 1e-6, "service_rate": 1e9}),
        ("decimal_input", {"arrival_rate": Decimal("1.0"), "service_rate": Decimal("2.0")}),
        ("fraction_input", {"arrival_rate": Fraction(1, 2), "service_rate": Fraction(2, 1)}),
        ("ordered_dict", OrderedDict([("arrival_rate", 1.0), ("service_rate", 2.0)])),
        ("string_input", {"arrival_rate": "1", "service_rate": "2"}),
        ("missing_key", {"arrival_rate": 1.0}),
    ]
    results = []
    for label, payload in probes:
        try:
            out = queue(payload)
            is_neg_zero = (
                isinstance(out.get("utilization"), float)
                and out["utilization"] == 0.0
                and math.copysign(1.0, out["utilization"]) < 0
            )
            results.append({
                "label": label,
                "status": "ACCEPTED",
                "output": out,
                "negative_zero_utilization": is_neg_zero,
            })
        except Exception as exc:
            results.append({
                "label": label,
                "status": "RAISED",
                "exception_type": type(exc).__name__,
                "exception_msg": str(exc),
            })
    return results


def main():
    report = {
        "environment": run_env_and_replay(),
        "exp1_near_critical_heavy_traffic": exp1_near_critical_heavy_traffic(),
        "exp2_stability_boundary_and_rounding": exp2_stability_boundary_and_rounding(),
        "exp3_extreme_ratios": exp3_extreme_ratios(),
        "exp4_input_validation": exp4_input_validation(),
    }
    out_path = Path(__file__).resolve().parent / "exp_track4_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps({
        "git_head": report["environment"]["git_head"],
        "python": report["environment"]["python_version"].split()[0],
        "audit_replay_pass": report["environment"]["audit_replay"]["pass_replay"],
        "examples_sha256": report["environment"]["examples_sha256"],
        "false_unstable_count": len(report["exp2_stability_boundary_and_rounding"]["false_unstable_when_a_lt_m"]),
    }, indent=2))


if __name__ == "__main__":
    main()
