import json
import math
import os
import sys
import time
from itertools import combinations

ENGINE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "engines", "six-engine-preview")
)
sys.path.insert(0, ENGINE_DIR)

from regret_matching import regret
from ramsey import ramsey


def l1_dist(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def linf_dist(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def verify_zero_sum_bounds(matrix, p, q, lower, upper):
    cols = list(zip(*matrix))
    calc_lower = min(math.fsum(x * y for x, y in zip(col, p)) for col in cols)
    calc_upper = max(math.fsum(x * y for x, y in zip(row, q)) for row in matrix)
    return {
        "lower_diff": abs(calc_lower - lower),
        "upper_diff": abs(calc_upper - upper),
        "raw_gap": calc_upper - calc_lower,
        "row_sum_err": sum(p) - 1.0,
        "col_sum_err": sum(q) - 1.0,
    }


def run_regret_analytical_tests():
    cases = [
        {
            "name": "matching_pennies_2x2",
            "payoffs": [[1, -1], [-1, 1]],
            "exact_p": [0.5, 0.5],
            "exact_q": [0.5, 0.5],
            "exact_v": 0.0,
        },
        {
            "name": "skewed_2x2",
            "payoffs": [[3, 0], [0, 1]],
            "exact_p": [0.25, 0.75],
            "exact_q": [0.25, 0.75],
            "exact_v": 0.75,
        },
        {
            "name": "asymmetric_2x3",
            "payoffs": [[3, -1, 2], [-1, 2, 0]],
            "exact_p": [3 / 7, 4 / 7],
            "exact_q": [3 / 7, 4 / 7, 0.0],
            "exact_v": 5 / 7,
        },
        {
            "name": "asymmetric_3x2",
            "payoffs": [[1, -2], [-3, 4], [0, 1]],
            "exact_p": [0.25, 0.0, 0.75],
            "exact_q": [0.75, 0.25],
            "exact_v": 0.25,
        },
        {
            "name": "strictly_dominated_3x3",
            "payoffs": [[2, 1, 5], [0, 3, 4], [-1, 0, 0]],
            "exact_p": [0.75, 0.25, 0.0],
            "exact_q": [0.5, 0.5, 0.0],
            "exact_v": 1.5,
        },
    ]

    results = []
    for c in cases:
        t0 = time.perf_counter()
        res = regret({"payoffs": c["payoffs"], "steps": 10000})
        dt = time.perf_counter() - t0
        bounds = verify_zero_sum_bounds(
            c["payoffs"],
            res["row_policy"],
            res["column_policy"],
            res["lower_value"],
            res["upper_value"],
        )
        results.append(
            {
                "name": c["name"],
                "steps": 10000,
                "exact_v": c["exact_v"],
                "lower_value": res["lower_value"],
                "upper_value": res["upper_value"],
                "duality_gap": res["duality_gap"],
                "p_l1_err": l1_dist(res["row_policy"], c["exact_p"]),
                "q_l1_err": l1_dist(res["column_policy"], c["exact_q"]),
                "row_policy": res["row_policy"],
                "column_policy": res["column_policy"],
                "bounds_check": bounds,
                "runtime_sec": dt,
            }
        )
    return results


def run_regret_convergence_tests():
    rps_3x3 = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    rpsls_5x5 = [
        [0, -1, 1, 1, -1],
        [1, 0, -1, -1, 1],
        [-1, 1, 0, 1, -1],
        [-1, 1, -1, 0, 1],
        [1, -1, 1, -1, 0],
    ]
    biased_cyclic_3x3 = [[0, -2, 1], [2, 0, -1], [-1, 1, 0]]
    skewed_2x2 = [[3, 0], [0, 1]]

    games = [
        ("rps_3x3", rps_3x3, [1 / 3] * 3, [1 / 3] * 3, 0.0),
        ("rpsls_5x5", rpsls_5x5, [0.2] * 5, [0.2] * 5, 0.0),
        ("biased_cyclic_3x3", biased_cyclic_3x3, [0.25, 0.25, 0.5], [0.25, 0.25, 0.5], 0.0),
        ("skewed_2x2", skewed_2x2, [0.25, 0.75], [0.25, 0.75], 0.75),
    ]

    step_grid = [1, 10, 50, 100, 500, 1000, 2500, 5000, 10000]
    out = {}
    for name, payoffs, ep, eq, ev in games:
        series = []
        for s in step_grid:
            res = regret({"payoffs": payoffs, "steps": s})
            series.append(
                {
                    "steps": s,
                    "duality_gap": res["duality_gap"],
                    "lower_value": res["lower_value"],
                    "upper_value": res["upper_value"],
                    "p_l1_err": l1_dist(res["row_policy"], ep),
                    "q_l1_err": l1_dist(res["column_policy"], eq),
                    "gap_times_sqrt_T": res["duality_gap"] * math.sqrt(s),
                }
            )
        # Fit log-log slope of duality_gap vs steps for steps >= 50 where gap > 0
        pts = [(math.log(r["steps"]), math.log(r["duality_gap"])) for r in series if r["steps"] >= 50 and r["duality_gap"] > 0]
        slope = None
        if len(pts) >= 2:
            mx = sum(x for x, _ in pts) / len(pts)
            my = sum(y for _, y in pts) / len(pts)
            num = sum((x - mx) * (y - my) for x, y in pts)
            den = sum((x - mx) ** 2 for x, _ in pts)
            slope = num / den if den > 0 else None
        out[name] = {"log_log_slope": slope, "series": series}
    return out


def run_regret_scale_and_edge_tests():
    results = {}

    # 1. Uniform extreme scales
    for label, scale in [("1e9", 1e9), ("1e-9", 1e-9), ("1e-300", 1e-300), ("1e-320_subnormal", 1e-320)]:
        payoffs = [[3 * scale, 0.0], [0.0, 1 * scale]] if 3 * scale <= 1e9 else [[scale, 0.0], [0.0, scale / 3.0]]
        res = regret({"payoffs": payoffs, "steps": 10000})
        bounds = verify_zero_sum_bounds(
            payoffs, res["row_policy"], res["column_policy"], res["lower_value"], res["upper_value"]
        )
        results[f"uniform_{label}"] = {
            "payoffs": payoffs,
            "duality_gap": res["duality_gap"],
            "lower_value": res["lower_value"],
            "upper_value": res["upper_value"],
            "row_policy": res["row_policy"],
            "column_policy": res["column_policy"],
            "bounds_check": bounds,
        }

    # 2. Mixed-scale adversarial game: [[1e9, 0], [0, 1]]
    # Exact Nash: p* = [1/(1e9+1), 1e9/(1e9+1)], v* = 1e9/(1e9+1) ~= 0.999999999
    mixed_1 = [[1e9, 0.0], [0.0, 1.0]]
    res_m1 = regret({"payoffs": mixed_1, "steps": 10000})
    exact_v_m1 = 1e9 / (1e9 + 1.0)
    results["mixed_scale_1e9_vs_1"] = {
        "exact_v": exact_v_m1,
        "lower_value": res_m1["lower_value"],
        "upper_value": res_m1["upper_value"],
        "duality_gap": res_m1["duality_gap"],
        "row_policy": res_m1["row_policy"],
        "column_policy": res_m1["column_policy"],
    }

    # 3. Near-tie at 1e9 (ULP absorption / cancellation test)
    # At 1e9, ULP is 2^-22 ~= 2.38e-7.
    mixed_2 = [[1e9, 1e9 - 1e-4], [0.0, 1.0]]
    res_m2 = regret({"payoffs": mixed_2, "steps": 10000})
    results["mixed_scale_ulp_near_1e9"] = {
        "payoffs": mixed_2,
        "lower_value": res_m2["lower_value"],
        "upper_value": res_m2["upper_value"],
        "duality_gap": res_m2["duality_gap"],
        "row_policy": res_m2["row_policy"],
        "column_policy": res_m2["column_policy"],
    }

    # 4. 16x16 max-size cyclic circulant zero-sum game
    n = 16
    circ16 = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(1, n):
            j = (i + k) % n
            circ16[i][j] = 1 if k <= 7 else (-1 if k >= 9 else 0)
    t0 = time.perf_counter()
    res_16 = regret({"payoffs": circ16, "steps": 10000})
    dt_16 = time.perf_counter() - t0
    bounds_16 = verify_zero_sum_bounds(
        circ16, res_16["row_policy"], res_16["column_policy"], res_16["lower_value"], res_16["upper_value"]
    )
    results["max_size_16x16_circulant"] = {
        "duality_gap": res_16["duality_gap"],
        "lower_value": res_16["lower_value"],
        "upper_value": res_16["upper_value"],
        "p_l1_from_uniform": l1_dist(res_16["row_policy"], [1 / 16] * 16),
        "bounds_check": bounds_16,
        "runtime_sec": dt_16,
    }

    # 5. Degenerate / constant games
    for label, mat in [("1x1_zero", [[0]]), ("2x2_const_1e9", [[1e9, 1e9], [1e9, 1e9]])]:
        res_d = regret({"payoffs": mat, "steps": 100})
        results[label] = res_d

    # 6. Validation boundary checks
    val_checks = {}
    bad_inputs = [
        ("bool_payoff", {"payoffs": [[True]], "steps": 1}),
        ("nan_payoff", {"payoffs": [[float("nan")]], "steps": 1}),
        ("inf_payoff", {"payoffs": [[float("inf")]], "steps": 1}),
        ("over_1e9", {"payoffs": [[1e9 + 1.0]], "steps": 1}),
        ("steps_zero", {"payoffs": [[0]], "steps": 0}),
        ("steps_10001", {"payoffs": [[0]], "steps": 10001}),
        ("steps_bool", {"payoffs": [[0]], "steps": True}),
        ("matrix_17x1", {"payoffs": [[0]] * 17, "steps": 1}),
        ("matrix_1x17", {"payoffs": [[0] * 17], "steps": 1}),
        ("ragged_matrix", {"payoffs": [[0, 1], [0]], "steps": 1}),
    ]
    for label, inp in bad_inputs:
        try:
            regret(inp)
            val_checks[label] = "ACCEPTED"
        except ValueError as e:
            val_checks[label] = f"ValueError: {e}"
        except Exception as e:
            val_checks[label] = f"{type(e).__name__}: {e}"
    results["validation_checks"] = val_checks

    return results


def verify_ramsey_witness(n, red_edges):
    all_edges = set(combinations(range(n), 2))
    red_set = {tuple(sorted(e)) for e in red_edges}
    blue_set = all_edges - red_set

    red_triangles = 0
    blue_triangles = 0
    for a, b, c in combinations(range(n), 3):
        tri = {(a, b), (a, c), (b, c)}
        if tri.issubset(red_set):
            red_triangles += 1
        if tri.issubset(blue_set):
            blue_triangles += 1

    deg_seq = sorted(
        sum(1 for e in red_set if v in e) for v in range(n)
    )
    return {
        "red_edge_count": len(red_set),
        "blue_edge_count": len(blue_set),
        "red_triangles": red_triangles,
        "blue_triangles": blue_triangles,
        "red_degree_sequence": deg_seq,
    }


def run_ramsey_tests():
    exhaustive = []
    for n in range(3, 7):
        total_colourings = 1 << (n * (n - 1) // 2)
        sym_reduced = total_colourings // 2
        t0 = time.perf_counter()
        res = ramsey({"nodes": n})
        dt = time.perf_counter() - t0
        entry = {
            "nodes": n,
            "total_edges": n * (n - 1) // 2,
            "total_colourings": total_colourings,
            "symmetry_reduced_space": sym_reduced,
            "status": res["status"],
            "colourings_examined": res["colourings_examined"],
            "fraction_of_reduced_space": res["colourings_examined"] / sym_reduced,
            "red_edges": res["red_edges"],
            "formal_kernel_verified": res["formal_kernel_verified"],
            "runtime_sec": dt,
        }
        if res["status"] == "COUNTEREXAMPLE":
            entry["witness_verification"] = verify_ramsey_witness(n, res["red_edges"])
        exhaustive.append(entry)

    val_checks = {}
    for label, inp in [
        ("nodes_2", {"nodes": 2}),
        ("nodes_7", {"nodes": 7}),
        ("nodes_bool", {"nodes": True}),
        ("nodes_float", {"nodes": 5.0}),
        ("missing_nodes", {}),
        ("non_dict", [5]),
    ]:
        try:
            ramsey(inp)
            val_checks[label] = "ACCEPTED"
        except ValueError as e:
            val_checks[label] = f"ValueError: {e}"
        except Exception as e:
            val_checks[label] = f"{type(e).__name__}: {e}"

    return {"exhaustive_3_to_6": exhaustive, "validation_checks": val_checks}


def main():
    out = {
        "regret_analytical": run_regret_analytical_tests(),
        "regret_convergence": run_regret_convergence_tests(),
        "regret_scale_and_edge": run_regret_scale_and_edge_tests(),
        "ramsey": run_ramsey_tests(),
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp_track1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
