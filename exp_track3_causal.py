"""Track 3: Computational experiments for DartLab-Genome causal.py."""
import json
import math
import sys
from pathlib import Path

ENGINE_DIR = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-1617\engines\six-engine-preview")
OUT_PATH = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-1617\experiments\exp_track3_results.json")
sys.path.insert(0, str(ENGINE_DIR))

from causal import identify, estimate, validate_protocol


def base_protocol(**overrides):
    p = dict(
        treatment="t",
        outcome="y",
        estimand="ATE",
        selection="unselected",
        confounders=[],
        mediators=[],
        colliders=[],
        adjust=[],
        observed=["t", "y"],
        edges=[["t", "y"]],
        consistency=True,
        exchangeability=True,
        measurement=True,
        temporal_order=True,
        no_interference=True,
        positivity=True,
    )
    p.update(overrides)
    return p


def run_simpsons_paradox():
    # Structural truth: Y = 20*Z + 2*T -> true ATE = +2.0
    # Z=0: 90 treated, 10 control; Z=1: 10 treated, 90 control
    rows = []
    for _ in range(90):
        rows.append({"z": 0, "t": 1, "y": 2})
        rows.append({"z": 1, "t": 0, "y": 20})
    for _ in range(10):
        rows.append({"z": 0, "t": 0, "y": 0})
        rows.append({"z": 1, "t": 1, "y": 22})

    t1 = [r["y"] for r in rows if r["t"] == 1]
    t0 = [r["y"] for r in rows if r["t"] == 0]
    naive_diff = sum(t1) / len(t1) - sum(t0) / len(t0)

    p_adj = base_protocol(
        confounders=["z"],
        adjust=["z"],
        observed=["t", "y", "z"],
        edges=[["z", "t"], ["z", "y"], ["t", "y"]],
    )
    res_adj = estimate(p_adj, rows)

    p_unadj = base_protocol(
        confounders=["z"],
        adjust=[],
        observed=["t", "y", "z"],
        edges=[["z", "t"], ["z", "y"], ["t", "y"]],
    )
    res_unadj = estimate(p_unadj, rows)

    return {
        "true_ate": 2.0,
        "naive_diff_in_means": naive_diff,
        "adjusted_result": res_adj,
        "unadjusted_result": res_unadj,
    }


def run_collider_and_mbias_traps():
    # M-bias: u1 -> t, u1 -> m, u2 -> m, u2 -> y, t -> y
    # True ATE = 3.0. Notice colliders=[] (undeclared collider!)
    rows = []
    for u1 in (0, 1):
        for u2 in (0, 1):
            for t in (0, 1):
                m = 1 if (u1 == 1 and u2 == 1) else 0
                y = 3 * t + 5 * u2
                rows.append({"t": t, "y": y, "m": m, "c": m})

    m_edges = [["u1", "t"], ["u1", "m"], ["u2", "m"], ["u2", "y"], ["t", "y"]]
    p_mbias_no_adj = base_protocol(
        observed=["t", "y", "m"],
        adjust=[],
        colliders=[],
        edges=m_edges,
    )
    p_mbias_adj_undeclared = base_protocol(
        observed=["t", "y", "m"],
        adjust=["m"],
        colliders=[],
        edges=m_edges,
    )
    p_mbias_descendant = base_protocol(
        observed=["t", "y", "m", "c"],
        adjust=["c"],
        colliders=[],
        edges=m_edges + [["m", "c"]],
    )
    p_post_treatment_collider = base_protocol(
        observed=["t", "y", "c"],
        adjust=["c"],
        colliders=[],
        edges=[["t", "y"], ["t", "c"], ["y", "c"]],
    )
    p_undeclared_mediator = base_protocol(
        observed=["t", "y", "m"],
        adjust=["m"],
        mediators=[],
        edges=[["t", "m"], ["m", "y"], ["t", "y"]],
    )
    p_harmless_collider = base_protocol(
        observed=["t", "y", "c"],
        adjust=["c"],
        colliders=[],
        edges=[["t", "y"], ["a", "c"], ["b", "c"]],
    )

    return {
        "mbias_unadjusted": estimate(p_mbias_no_adj, rows),
        "mbias_adjust_undeclared_collider": identify(p_mbias_adj_undeclared),
        "mbias_adjust_collider_descendant": identify(p_mbias_descendant),
        "post_treatment_undeclared_collider": identify(p_post_treatment_collider),
        "undeclared_mediator_adjust": identify(p_undeclared_mediator),
        "harmless_disconnected_collider": identify(p_harmless_collider),
    }


def run_positivity_and_strata():
    p = base_protocol(
        confounders=["z"],
        adjust=["z"],
        observed=["t", "y", "z"],
        edges=[["z", "t"], ["z", "y"], ["t", "y"]],
    )
    # Near-positivity: N=2000; z=0 has 1 treated (outlier y=103) & 999 control (y=0) -> e(0)=0.001
    # z=1 has 500 treated (y=3) & 500 control (y=0).
    # True ATE in z=1 is 3; in z=0 single noisy treated unit gives stratum diff 103.
    # Sample-weighted ATE = 0.5*103 + 0.5*3 = 53.0
    rows_near = (
        [{"z": 0, "t": 1, "y": 103}]
        + [{"z": 0, "t": 0, "y": 0} for _ in range(999)]
        + [{"z": 1, "t": 1, "y": 3} for _ in range(500)]
        + [{"z": 1, "t": 0, "y": 0} for _ in range(500)]
    )
    res_near = estimate(p, rows_near)

    # Empirical positivity violation: z=0 has 0 treated
    rows_empty_arm = [
        {"z": 0, "t": 0, "y": 0},
        {"z": 1, "t": 0, "y": 0},
        {"z": 1, "t": 1, "y": 3},
    ]
    res_empty_arm = estimate(p, rows_empty_arm)

    # Unseen stratum: z=2 never appears in rows, only z=0 and z=1 appear
    rows_unseen_stratum = [
        {"z": 0, "t": 0, "y": 0},
        {"z": 0, "t": 1, "y": 2},
        {"z": 1, "t": 0, "y": 10},
        {"z": 1, "t": 1, "y": 14},
    ]
    res_unseen = estimate(p, rows_unseen_stratum)

    return {
        "near_positivity_e_0001": res_near,
        "empirical_positivity_violation": res_empty_arm,
        "unseen_stratum_z2_omitted": res_unseen,
    }


def run_8_var_boundary():
    def make_k_vars(k):
        zs = [f"z{i}" for i in range(k)]
        edges = [["t", "y"]] + [[z, "t"] for z in zs] + [[z, "y"] for z in zs]
        return base_protocol(
            confounders=zs,
            adjust=zs,
            observed=["t", "y"] + zs,
            edges=edges,
        )

    p8 = make_k_vars(8)
    # 2^8 = 256 strata * 2 arms = 512 rows
    rows8 = []
    for mask in range(256):
        base_row = {f"z{i}": (mask >> i) & 1 for i in range(8)}
        for t in (0, 1):
            r = dict(base_row)
            r["t"] = t
            r["y"] = 5 * t + sum(base_row.values())
            rows8.append(r)
    res8 = estimate(p8, rows8)

    p9 = make_k_vars(9)
    res9 = identify(p9)
    return {"adjust_8_vars": res8, "adjust_9_vars": res9}


def run_1e12_cancellation():
    p = base_protocol()
    # 1000 rows: alternating +(1e12 - 1) and -(1e12 - 1) baseline, plus exact 0.25 treatment effect
    rows = []
    for i in range(500):
        rows.append({"t": 0, "y": (1e12 - 1.0) if i % 2 == 0 else -(1e12 - 1.0)})
        rows.append({"t": 1, "y": ((1e12 - 1.0) if i % 2 == 0 else -(1e12 - 1.0)) + 0.25})
    res_alt = estimate(p, rows)

    # Input-level IEEE-754 precision loss at y_t1 = 1e12 - 1e-4 vs y_t0 = 1e12
    y_minus = 1e12 - 1e-4
    res_small = estimate(p, [{"t": 0, "y": 1e12}, {"t": 1, "y": y_minus}])

    # Boundary check: abs(y) == 1e12 vs 1e12 + 0.25
    res_exact_max = estimate(p, [{"t": 0, "y": -1e12}, {"t": 1, "y": 1e12}])
    over_max_err = None
    try:
        estimate(p, [{"t": 0, "y": 0}, {"t": 1, "y": 1e12 + 0.25}])
    except ValueError as e:
        over_max_err = str(e)

    return {
        "alternating_1e12_minus1_plus_0_25": res_alt,
        "float_1e12_minus_1e_4_input": {"y_t1_repr": y_minus, "result": res_small},
        "exact_1e12_bounds": res_exact_max,
        "over_1e12_raises": over_max_err,
    }


def run_api_and_abstention_checks():
    results = {}

    # 1. Dead code check: missing 'confounders' key raises ValueError in validate_protocol
    # before identify() line 30 'incomplete causal description' can ever be reached.
    p_missing = base_protocol()
    del p_missing["confounders"]
    try:
        identify(p_missing)
        results["missing_confounders"] = "no error"
    except ValueError as e:
        results["missing_confounders"] = f"ValueError: {e}"

    # 2. Isolated treatment/outcome (edges=[]) returns 'unknown node' even though observed=['t','y']
    p_empty_edges = base_protocol(edges=[])
    results["empty_edges_isolated_ty"] = identify(p_empty_edges)

    # 3. Reverse temporal order (y -> t)
    results["reverse_temporal_order"] = identify(base_protocol(edges=[["y", "t"]]))

    # 4. Cycle (t -> a -> t)
    results["cycle"] = identify(base_protocol(edges=[["t", "a"], ["a", "t"], ["t", "y"]]))

    # 5. Bool treatment or outcome rejected
    bool_errs = {}
    for label, row in [("bool_t", {"t": True, "y": 1}), ("bool_y", {"t": 0, "y": True})]:
        try:
            estimate(base_protocol(), [row])
        except ValueError as e:
            bool_errs[label] = str(e)
    results["bool_rejection"] = bool_errs

    return results


def main():
    report = {
        "simpsons_paradox": run_simpsons_paradox(),
        "collider_and_mbias_traps": run_collider_and_mbias_traps(),
        "positivity_and_strata": run_positivity_and_strata(),
        "eight_var_boundary": run_8_var_boundary(),
        "outcome_1e12_cancellation": run_1e12_cancellation(),
        "api_and_abstention_checks": run_api_and_abstention_checks(),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
