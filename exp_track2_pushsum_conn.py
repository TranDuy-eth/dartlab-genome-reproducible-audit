import json
import math
import os
import sys
import time
from pathlib import Path

ENGINE_DIR = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-1617\engines\six-engine-preview")
sys.path.insert(0, str(ENGINE_DIR))

from push_sum import push_sum
from connectivity import graph


def run_case(name, fn, payload):
    t0 = time.perf_counter()
    try:
        out = fn(payload)
        dt = time.perf_counter() - t0
        return {"name": name, "status": "OK", "elapsed_s": round(dt, 6), "output": out}
    except Exception as exc:
        dt = time.perf_counter() - t0
        return {
            "name": name,
            "status": "ERROR",
            "elapsed_s": round(dt, 6),
            "error_type": type(exc).__name__,
            "error_msg": str(exc),
        }


def experiment_push_sum():
    results = []

    # 1. Topology suite (n=10, steps=100, initial=[0,1,...,9], analytical mean=4.5)
    n = 10
    init10 = list(range(n))
    mean10 = 4.5
    topologies = {
        "strongly_connected_cycle_10": [[i, (i + 1) % n] for i in range(n)],
        "strongly_connected_complete_10": [[i, j] for i in range(n) for j in range(n) if i != j],
        "weakly_connected_line_sink_10": [[i, i + 1] for i in range(n - 1)],
        "sink_hub_star_in_10": [[i, 0] for i in range(1, n)],
        "source_hub_star_out_10": [[0, i] for i in range(1, n)],
        "undirected_star_10": [[0, i] for i in range(1, n)] + [[i, 0] for i in range(1, n)],
        "bipartite_k5_5_undirected": [[i, j] for i in range(5) for j in range(5, 10)]
        + [[j, i] for i in range(5) for j in range(5, 10)],
        "barbell_2x5_bridge": (
            [[i, j] for i in range(5) for j in range(5) if i != j]
            + [[i, j] for i in range(5, 10) for j in range(5, 10) if i != j]
            + [[4, 5], [5, 4]]
        ),
        "disconnected_2_cycles_5": (
            [[i, (i + 1) % 5] for i in range(5)]
            + [[5 + i, 5 + (i + 1) % 5] for i in range(5)]
        ),
    }

    for tname, edges in topologies.items():
        res = run_case(
            f"topo_{tname}_steps100",
            push_sum,
            {"initial": init10, "edges": edges, "steps": 100},
        )
        res["expected_mean"] = mean10
        if res["status"] == "OK":
            ests = res["output"]["estimates"]
            res["summary"] = {
                "min_est": min(ests),
                "max_est": max(ests),
                "max_error": res["output"]["max_error"],
                "mass_error": res["output"]["mass_error"],
                "weight_error": res["output"]["weight_error"],
            }
            del res["output"]["estimates"]
        results.append(res)

    # 2. Periodic bipartite check: K_{2,2} (0,1 <-> 2,3) with initial [0, 0, 10, 10], mean=5.0
    # Without self-loops, bipartite graph oscillates forever; with self-loops it should converge.
    bipartite_edges = [[0, 2], [0, 3], [1, 2], [1, 3], [2, 0], [2, 1], [3, 0], [3, 1]]
    for steps in [1, 2, 5, 10, 20, 50]:
        res = run_case(
            f"bipartite_k2_2_steps{steps}",
            push_sum,
            {"initial": [0.0, 0.0, 10.0, 10.0], "edges": bipartite_edges, "steps": steps},
        )
        res["expected_mean"] = 5.0
        results.append(res)

    # 3. Underflow trigger conditions:
    # A) 2-node sink: 0 -> 1. Node 0 weight = 2^(-steps). 1e-280 ~ 2^(-930.14), so steps=930 OK, steps=931 underflows.
    for steps in [929, 930, 931]:
        res = run_case(
            f"underflow_2node_sink_steps{steps}",
            push_sum,
            {"initial": [10.0, 0.0], "edges": [[0, 1]], "steps": steps},
        )
        if res["status"] == "OK":
            res["expected_node0_est"] = 10.0
            res["expected_node1_est"] = 5.0
        results.append(res)

    # B) High out-degree source (n=128, node 0 -> 1..127, no incoming to 0):
    # w_0(t) = 128^(-t) = 2^(-7t). Underflow at 7t > 930.14 => t = 133 (2^-931 < 1e-280).
    edges_128_source = [[0, j] for j in range(1, 128)]
    for steps in [132, 133]:
        res = run_case(
            f"underflow_128_source_steps{steps}",
            push_sum,
            {"initial": [1.0] * 128, "edges": edges_128_source, "steps": steps},
        )
        if res["status"] == "OK":
            res["summary"] = {
                "max_error": res["output"]["max_error"],
                "mass_error": res["output"]["mass_error"],
                "weight_error": res["output"]["weight_error"],
            }
            del res["output"]["estimates"]
        results.append(res)

    # 4. Catastrophic cancellation in sums (extreme initial values 1e9 alongside 1e-9)
    k3_edges = [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]]
    cancellation_cases = [
        ("cancel_order_pos_tiny_neg", [1e9, 1e-9, -1e9], 1e-9 / 3.0),
        ("cancel_order_pos_neg_tiny", [1e9, -1e9, 1e-9], 1e-9 / 3.0),
        ("cancel_order_pos_1_neg", [1e9, 1.0, -1e9], 1.0 / 3.0),
        ("cancel_order_pos_neg_1", [1e9, -1e9, 1.0], 1.0 / 3.0),
        ("cancel_2node_pos_neg_tiny_pair", [1e9, -1e9 + 1e-9], 1e-9 / 2.0),
        ("cancel_128_1e9_and_127_1e_9", [1e9] + [1e-9] * 127, (1e9 + 127 * 1e-9) / 128.0),
    ]
    for cname, init_vec, exact_mean in cancellation_cases:
        edges = (
            k3_edges
            if len(init_vec) == 3
            else ([[0, 1], [1, 0]] if len(init_vec) == 2 else [[i, (i + 1) % 128] for i in range(128)])
        )
        res = run_case(
            cname,
            push_sum,
            {"initial": init_vec, "edges": edges, "steps": 20},
        )
        res["exact_analytical_mean"] = exact_mean
        if res["status"] == "OK":
            ests = res["output"]["estimates"]
            res["summary"] = {
                "initial_mean_reported": res["output"]["initial_mean"],
                "est_0": ests[0],
                "max_error_reported": res["output"]["max_error"],
                "true_max_error_vs_exact": max(abs(e - exact_mean) for e in ests),
                "mass_error": res["output"]["mass_error"],
                "weight_error": res["output"]["weight_error"],
            }
            del res["output"]["estimates"]
        results.append(res)

    # 5. Slow-mixing max-budget (n=128, steps=1000): directed cycle C_128 and barbell(64,64)
    c128_edges = [[i, (i + 1) % 128] for i in range(128)]
    res_c128 = run_case(
        "slow_mix_c128_steps1000",
        push_sum,
        {"initial": list(range(128)), "edges": c128_edges, "steps": 1000},
    )
    if res_c128["status"] == "OK":
        res_c128["expected_mean"] = 63.5
        res_c128["summary"] = {
            "max_error": res_c128["output"]["max_error"],
            "mass_error": res_c128["output"]["mass_error"],
            "weight_error": res_c128["output"]["weight_error"],
        }
        del res_c128["output"]["estimates"]
    results.append(res_c128)

    # Barbell: two 32-node cliques (2*32*31 = 1984 edges) + bridge [31,32],[32,31] = 1986 <= 4096
    barbell64_edges = (
        [[i, j] for i in range(32) for j in range(32) if i != j]
        + [[i, j] for i in range(32, 64) for j in range(32, 64) if i != j]
        + [[31, 32], [32, 31]]
    )
    res_bb64 = run_case(
        "slow_mix_barbell64_steps1000",
        push_sum,
        {"initial": [0.0] * 32 + [100.0] * 32, "edges": barbell64_edges, "steps": 1000},
    )
    if res_bb64["status"] == "OK":
        res_bb64["expected_mean"] = 50.0
        res_bb64["summary"] = {
            "max_error": res_bb64["output"]["max_error"],
            "mass_error": res_bb64["output"]["mass_error"],
            "weight_error": res_bb64["output"]["weight_error"],
        }
        del res_bb64["output"]["estimates"]
    results.append(res_bb64)

    # 6. Duplicate edges, self-loops, and validation edge cases
    dup_edges = [[0, 1]] * 100 + [[1, 0]] * 1 + [[0, 0]] * 50
    res_dup = run_case(
        "duplicate_and_self_loop_dedup",
        push_sum,
        {"initial": [0.0, 10.0], "edges": dup_edges, "steps": 10},
    )
    res_ref = run_case(
        "duplicate_reference_clean",
        push_sum,
        {"initial": [0.0, 10.0], "edges": [[0, 1], [1, 0]], "steps": 10},
    )
    results.append({"name": "duplicate_dedup_comparison", "dup": res_dup, "clean": res_ref})

    class ListSubclass(list):
        pass

    validation_cases = [
        ("val_out_of_range_edge_neg", {"initial": [1, 2], "edges": [[-1, 0]], "steps": 1}),
        ("val_out_of_range_edge_n", {"initial": [1, 2], "edges": [[0, 2]], "steps": 1}),
        ("val_bool_in_edge", {"initial": [1, 2], "edges": [[True, 0]], "steps": 1}),
        ("val_bool_in_initial", {"initial": [True, 2], "edges": [], "steps": 1}),
        ("val_nan_initial", {"initial": [float("nan"), 1], "edges": [], "steps": 1}),
        ("val_inf_initial", {"initial": [float("inf"), 1], "edges": [], "steps": 1}),
        ("val_gt_1e9_initial", {"initial": [1e9 + 1e-6, 1], "edges": [], "steps": 1}),
        ("val_steps_0", {"initial": [1, 2], "edges": [], "steps": 0}),
        ("val_n_129", {"initial": [1] * 129, "edges": [], "steps": 1}),
        ("val_edges_4097", {"initial": [1, 2], "edges": [[0, 1]] * 4097, "steps": 1}),
        ("val_list_subclass_edge", {"initial": [0.0, 10.0], "edges": [ListSubclass([0, 1])], "steps": 1}),
    ]
    for vname, payload in validation_cases:
        results.append(run_case(vname, push_sum, payload))

    return results


def experiment_connectivity():
    results = []

    # 1. 10,000-node stress tests
    # A) 10,000-node path with 100,000 edges (9999 path edges + 90001 duplicate/self-loop edges)
    path_edges = [[i, i + 1] for i in range(9999)]
    # Add 90,001 extra chord/duplicate edges to hit 100,000 edge budget
    extra_edges = [[i % 10000, (i + 2) % 10000] for i in range(90001)]
    res_10k_dense = run_case(
        "stress_10000_nodes_100000_edges",
        graph,
        {"nodes": 10000, "edges": path_edges + extra_edges, "removed": []},
    )
    results.append(res_10k_dense)

    # B) 10,000-node star graph with center 0 removed -> 9999 isolated nodes
    star_10k = [[0, i] for i in range(1, 10000)]
    res_star_rem0 = run_case(
        "stress_10000_star_remove_center",
        graph,
        {"nodes": 10000, "edges": star_10k, "removed": [0]},
    )
    if res_star_rem0["status"] == "OK":
        sizes = res_star_rem0["output"]["component_sizes"]
        res_star_rem0["summary"] = {
            "num_components": len(sizes),
            "first_5_sizes": sizes[:5],
            "largest_component_fraction_original": res_star_rem0["output"]["largest_component_fraction_original"],
        }
        del res_star_rem0["output"]["component_sizes"]
    results.append(res_star_rem0)

    # C) 10,000-node path with every 100th node removed -> 100 components of size 99 (and 0)
    # Removed: 0, 100, 200, ..., 9900 (100 nodes) -> 100 components of size 99 each (99*100 = 9900 live nodes)
    rem_100 = list(range(0, 10000, 100))
    res_path_split = run_case(
        "stress_10000_path_remove_every_100th",
        graph,
        {"nodes": 10000, "edges": path_edges, "removed": rem_100},
    )
    if res_path_split["status"] == "OK":
        sizes = res_path_split["output"]["component_sizes"]
        res_path_split["summary"] = {
            "num_components": len(sizes),
            "unique_sizes": sorted(set(sizes)),
            "largest_component_fraction_original": res_path_split["output"]["largest_component_fraction_original"],
            "expected_fraction": 99 / 10000,
        }
        del res_path_split["output"]["component_sizes"]
    results.append(res_path_split)

    # D) 10,000-node all removed
    res_all_rem = run_case(
        "stress_10000_all_removed",
        graph,
        {"nodes": 10000, "edges": path_edges, "removed": list(range(10000))},
    )
    results.append(res_all_rem)

    # 2. Self-loops, duplicate edges, empty graph (0 edges)
    results.append(
        run_case(
            "conn_self_loops_and_duplicates",
            graph,
            {"nodes": 5, "edges": [[0, 0], [1, 1], [0, 1], [0, 1], [1, 0], [2, 3]], "removed": []},
        )
    )
    results.append(
        run_case(
            "conn_empty_edges_n5",
            graph,
            {"nodes": 5, "edges": [], "removed": []},
        )
    )
    results.append(
        run_case(
            "conn_fraction_precision_n3",
            graph,
            {"nodes": 3, "edges": [[0, 1]], "removed": [1]},
        )
    )

    # 3. Validation / Spec-to-code edge cases
    conn_val_cases = [
        ("conn_val_nodes_0", {"nodes": 0, "edges": []}),
        ("conn_val_nodes_10001", {"nodes": 10001, "edges": []}),
        ("conn_val_nodes_bool", {"nodes": True, "edges": []}),
        ("conn_val_removed_none", {"nodes": 3, "edges": [], "removed": None}),
        ("conn_val_removed_neg", {"nodes": 3, "edges": [], "removed": [-1]}),
        ("conn_val_removed_oob", {"nodes": 3, "edges": [], "removed": [3]}),
        ("conn_val_removed_bool", {"nodes": 3, "edges": [], "removed": [False]}),
        ("conn_val_removed_dups_10001", {"nodes": 3, "edges": [], "removed": [0] * 10001}),
        ("conn_val_edges_100001", {"nodes": 3, "edges": [[0, 1]] * 100001}),
        ("conn_val_edge_oob", {"nodes": 3, "edges": [[0, 3]]}),
        ("conn_val_edge_tuple", {"nodes": 3, "edges": [(0, 1)]}),
    ]
    for cname, payload in conn_val_cases:
        results.append(run_case(cname, graph, payload))

    return results


def main():
    out = {
        "python_version": sys.version,
        "push_sum_experiments": experiment_push_sum(),
        "connectivity_experiments": experiment_connectivity(),
    }
    out_path = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-1617\experiments\exp_track2_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"Push-sum cases: {len(out['push_sum_experiments'])}")
    print(f"Connectivity cases: {len(out['connectivity_experiments'])}")


if __name__ == "__main__":
    main()
