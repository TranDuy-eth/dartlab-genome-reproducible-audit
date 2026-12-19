"""Track B: V2 Alpha Exact Math Audit for DartLab Genome POIDH #1617 V2 Addendum.

Pure Python stdlib (zero SymPy) independent certificate & boundary-hardening audit
of engines/genome-engine-alpha/ and engines/math-research-preview/ at commit
a548f9678b13e669c885eb9cca4d0e007c498296.
"""

from __future__ import annotations

import itertools
import json
import math
import platform
import random
import re
import sys
import time
import tracemalloc
from fractions import Fraction
from pathlib import Path

SEED = 20261219
UPSTREAM_COMMIT = "a548f9678b13e669c885eb9cca4d0e007c498296"
UPSTREAM_ROOT = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\dartlab-genome-v2\upstream")
ALPHA_DIR = UPSTREAM_ROOT / "engines" / "genome-engine-alpha"
PREVIEW_DIR = UPSTREAM_ROOT / "engines" / "math-research-preview"
OUTPUT_JSON = Path(__file__).resolve().parent / "track_b_results.json"

sys.path.insert(0, str(ALPHA_DIR))
sys.path.insert(0, str(PREVIEW_DIR))

import exact_math  # noqa: E402
import exact_math_hardened  # noqa: E402
import math_expansion  # noqa: E402
import alpha_solvers  # noqa: E402
import engine_improvements  # noqa: E402


# ---------------------------------------------------------------------------
# Timing & Memory Helpers
# ---------------------------------------------------------------------------

def percentile(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(p * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def summarize_timings(ns_list: list[int], peak_bytes: int) -> dict:
    s = sorted(ns_list)
    n = len(s)
    median_ns = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) // 2
    return {
        "count": n,
        "median_ns": median_ns,
        "p95_ns": percentile(s, 0.95),
        "max_ns": s[-1] if s else 0,
        "tracemalloc_peak_bytes": peak_bytes,
    }


def timed_call(fn, *args):
    t0 = time.perf_counter_ns()
    res = fn(*args)
    dt = time.perf_counter_ns() - t0
    return res, dt


# ---------------------------------------------------------------------------
# Independent Reference Implementations (Zero SymPy, No Copied Engine Code)
# ---------------------------------------------------------------------------

def ref_leibniz_det(mat: list[list[Fraction]]) -> Fraction:
    n = len(mat)
    total = Fraction(0)
    for perm in itertools.permutations(range(n)):
        inv = 0
        for i in range(n):
            for j in range(i + 1, n):
                if perm[i] > perm[j]:
                    inv += 1
        prod = Fraction(1 if inv % 2 == 0 else -1)
        for i in range(n):
            prod *= mat[i][perm[i]]
        total += prod
    return total


def ref_poly_eval(coeffs: list[Fraction], x: Fraction | int) -> Fraction:
    val = Fraction(0)
    for c in reversed(coeffs):
        val = val * x + c
    return val


def ref_poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            out[i + j] += ca * cb
    while out and out[-1] == 0:
        out.pop()
    return out


def ref_poly_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    assert b and b[-1] != 0
    rem = list(a)
    while rem and rem[-1] == 0:
        rem.pop()
    if len(rem) < len(b):
        return [], rem
    quot = [Fraction(0)] * (len(rem) - len(b) + 1)
    lead_b = b[-1]
    while rem and len(rem) >= len(b):
        shift = len(rem) - len(b)
        factor = rem[-1] / lead_b
        quot[shift] = factor
        for i, cb in enumerate(b):
            rem[i + shift] -= factor * cb
        while rem and rem[-1] == 0:
            rem.pop()
    while quot and quot[-1] == 0:
        quot.pop()
    return quot, rem


def ref_hungarian_min(cost: list[list[Fraction]]) -> Fraction:
    """Independent O(n^3) Hungarian algorithm with exact Fraction arithmetic."""
    n = len(cost)
    u = [Fraction(0)] * (n + 1)
    v = [Fraction(0)] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv: list[Fraction | None] = [None] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta: Fraction | None = None
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if minv[j] is None or cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if delta is None or minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            assert delta is not None
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    assert minv[j] is not None
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return -v[0]


def rand_rational(rng: random.Random, max_num: int = 20, max_den: int = 7) -> str | int:
    if rng.random() < 0.45:
        return rng.randint(-max_num, max_num)
    num = rng.randint(-max_num, max_num)
    den = rng.randint(1, max_den)
    return f"{num}/{den}"


def to_fraction(v: str | int) -> Fraction:
    return Fraction(v)


def f_to_input(c: Fraction) -> str | int:
    return c.numerator if c.denominator == 1 else f"{c.numerator}/{c.denominator}"


def trim_f(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while out and out[-1] == 0:
        out.pop()
    return out


# ---------------------------------------------------------------------------
# Part 1: Verified Boundary & Input-Hardening Defects
# ---------------------------------------------------------------------------

def audit_defects() -> dict:
    results: dict = {}

    # 1A. exact_math_hardened.rational Zero-Denominator Regex Bypass
    bad_inputs = ["1/0", "-3/00", "0/0"]
    bypass_calls = {
        "rational": lambda s: exact_math_hardened.rational(s),
        "determinant": lambda s: exact_math_hardened.determinant([[s]]),
        "solve": lambda s: exact_math_hardened.solve([[1]], [s]),
        "poly": lambda s: exact_math_hardened.poly([s]),
        "derivative": lambda s: exact_math_hardened.derivative([1, s]),
        "polynomial_gcd": lambda s: exact_math_hardened.polynomial_gcd([s], [1]),
        "integer_roots": lambda s: math_expansion.integer_roots([1, s]),
        "recurrence": lambda s: math_expansion.recurrence([s], [1], 0),
        "interpolate": lambda s: math_expansion.interpolate([0], [s]),
        "assignment": lambda s: math_expansion.assignment([[s]]),
    }
    bypass_matrix = {}
    for fn_name, caller in bypass_calls.items():
        fn_outcomes = {}
        for s in bad_inputs:
            try:
                caller(s)
                fn_outcomes[s] = "NO_EXCEPTION"
            except Exception as exc:
                fn_outcomes[s] = type(exc).__name__
            assert fn_outcomes[s] == "ZeroDivisionError", f"{fn_name}({s!r}) -> {fn_outcomes[s]}"
        bypass_matrix[fn_name] = fn_outcomes

    # Verify proposed 1-line fix regex
    fixed_re = re.compile(r"[+-]?[0-9]+(?:/0*[1-9][0-9]*)?")
    rejected_zero_dens = ["1/0", "-3/00", "0/0", "+42/000", "5/0"]
    accepted_valid = ["0", "-5", "+7", "1/2", "-3/04", "0/1", "123/456", "+9/10"]
    for s in rejected_zero_dens:
        assert fixed_re.fullmatch(s) is None, f"Fix regex failed to reject {s!r}"
    for s in accepted_valid:
        assert fixed_re.fullmatch(s) is not None, f"Fix regex failed to accept {s!r}"
        Fraction(s)

    results["zero_denominator_regex_bypass"] = {
        "vulnerable_regex": r"[+-]?[0-9]+(?:/[0-9]+)?",
        "proposed_fix_regex": r"[+-]?[0-9]+(?:/0*[1-9][0-9]*)?",
        "affected_functions_count": len(bypass_matrix),
        "affected_functions": list(bypass_matrix.keys()),
        "observed_exceptions": bypass_matrix,
        "fix_verified_rejected": rejected_zero_dens,
        "fix_verified_accepted": accepted_valid,
    }

    # 1B. String-Iterable Type Confusion & Unbounded Derived Universe in math_expansion.py
    assign_str_res = math_expansion.assignment(["12", "34"])
    assert assign_str_res == (Fraction(5, 1), (0, 1)), f"Unexpected: {assign_str_res}"

    horn_str_known, horn_str_trace = math_expansion.horn("abc", [("a", "d")])
    assert horn_str_known == ["a", "b", "c", "d"]
    assert horn_str_trace == [[0, "d"]]

    try:
        math_expansion.horn([[], [1]], [])
        unhashable_exc = "NO_EXCEPTION"
    except Exception as exc:
        unhashable_exc = type(exc).__name__
    assert unhashable_exc == "TypeError"

    # Derived universe expansion up to 384 atoms (128 initial facts + 256 rule heads)
    facts_128 = [f"f{i}" for i in range(128)]
    rules_256 = [(["f0"], f"r{j}") for j in range(256)]
    known_384, trace_256 = math_expansion.horn(facts_128, rules_256)
    assert len(known_384) == 384
    assert len(trace_256) == 256

    results["string_iterable_and_universe_defects"] = {
        "assignment_string_matrix_input": ["12", "34"],
        "assignment_string_matrix_output": [str(assign_str_res[0]), list(assign_str_res[1])],
        "horn_string_facts_input": {"facts": "abc", "rules": [["a", "d"]]},
        "horn_string_facts_output": {"known": horn_str_known, "trace": horn_str_trace},
        "horn_unhashable_atoms_exception": unhashable_exc,
        "horn_max_derived_universe_size": len(known_384),
        "horn_max_trace_length": len(trace_256),
    }

    # 1C. Boundary & Cross-Module Input Semantics
    gcd_zero = exact_math_hardened.polynomial_gcd([0], [0])
    assert gcd_zero == []

    em_sci = exact_math.rational("1e2")
    assert em_sci == Fraction(100, 1)
    try:
        exact_math_hardened.rational("1e2")
        emh_sci_exc = "NO_EXCEPTION"
    except Exception as exc:
        emh_sci_exc = type(exc).__name__
    assert emh_sci_exc == "ValueError"

    try:
        engine_improvements.queue_mmc(0.5, 1.0, 2)
        q_float_exc = "NO_EXCEPTION"
    except Exception as exc:
        q_float_exc = type(exc).__name__
    assert q_float_exc == "ValueError"
    q_str_ok = engine_improvements.queue_mmc("0.5", "1", 2)
    assert q_str_ok["status"] == "reference" and q_str_ok["rho"] == "1/4"

    results["boundary_cross_module_semantics"] = {
        "polynomial_gcd_zeros": gcd_zero,
        "exact_math_rational_1e2": str(em_sci),
        "exact_math_hardened_rational_1e2_exception": emh_sci_exc,
        "queue_mmc_float_rejected": q_float_exc,
        "queue_mmc_string_float_accepted": q_str_ok,
    }

    return results


# ---------------------------------------------------------------------------
# Part 2: Exhaustive Independent Certificate Checker (>= 2,400 seeded cases)
# ---------------------------------------------------------------------------

def run_certificates(rng: random.Random) -> tuple[dict, int]:
    suites: dict = {}
    total_cases = 0

    def run_suite(name: str, count: int, fn):
        nonlocal total_cases
        tracemalloc.start()
        times: list[int] = []
        passed = 0
        for i in range(count):
            dt = fn(i)
            times.append(dt)
            passed += 1
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        total_cases += passed
        stats = summarize_timings(times, peak)
        stats["passed"] = passed
        stats["failed"] = count - passed
        suites[name] = stats

    # 1. determinant (200 cases, up to 6x6 Leibniz reference)
    def check_det(idx: int) -> int:
        n = (idx % 6) + 1
        mat_in = [[rand_rational(rng, 10, 5) for _ in range(n)] for _ in range(n)]
        if idx % 10 == 0 and n >= 2:
            mat_in[1] = list(mat_in[0])  # force singular
        mat_f = [[to_fraction(x) for x in r] for r in mat_in]
        got, dt = timed_call(exact_math_hardened.determinant, mat_in)
        expected = ref_leibniz_det(mat_f)
        assert got == expected, f"det mismatch: {got} != {expected}"
        return dt

    run_suite("determinant", 200, check_det)

    # 2. solve (200 cases: nonsingular residual == 0 + singular ABSTAIN)
    def check_solve(idx: int) -> int:
        n = (idx % 6) + 1
        mat_in = [[rand_rational(rng, 10, 5) for _ in range(n)] for _ in range(n)]
        rhs_in = [rand_rational(rng, 10, 5) for _ in range(n)]
        if idx % 5 == 0 and n >= 2:
            mat_in[n - 1] = list(mat_in[0])  # singular
        mat_f = [[to_fraction(x) for x in r] for r in mat_in]
        rhs_f = [to_fraction(x) for x in rhs_in]
        got, dt = timed_call(exact_math_hardened.solve, mat_in, rhs_in)
        det = ref_leibniz_det(mat_f)
        if det == 0:
            assert got["status"] == "ABSTAIN"
        else:
            assert got["status"] == "unique"
            sol = [Fraction(s) for s in got["solution"]]
            assert len(sol) == n
            for row, bi in zip(mat_f, rhs_f):
                residual = sum(c * x for c, x in zip(row, sol)) - bi
                assert residual == 0
        return dt

    run_suite("solve", 200, check_solve)

    # 3. bezout (200 cases)
    def check_bezout(idx: int) -> int:
        if idx == 0:
            a, b = 0, 0
        elif idx < 20:
            a = rng.choice([0, 1, -1, rng.randint(-10**79, 10**79)])
            b = rng.choice([0, 1, -1, rng.randint(-10**79, 10**79)])
        else:
            scale = 10**75 if idx % 4 == 0 else 10**6
            a = rng.randint(-scale, scale)
            b = rng.randint(-scale, scale)
        (g, u, w), dt = timed_call(exact_math_hardened.bezout, a, b)
        assert g >= 0
        assert g == math.gcd(a, b)
        if g == 0:
            assert a == 0 and b == 0
        else:
            assert a % g == 0 and b % g == 0
        assert a * u + b * w == g
        return dt

    run_suite("bezout", 200, check_bezout)

    # 4. derivative (200 cases)
    def check_derivative(idx: int) -> int:
        deg = idx % 15
        p_in = [rand_rational(rng, 15, 6) for _ in range(deg + 1)]
        p_f = trim_f([to_fraction(x) for x in p_in])
        got, dt = timed_call(exact_math_hardened.derivative, p_in)
        expected = trim_f([i * p_f[i] for i in range(1, len(p_f))])
        assert got == expected
        # Algebraic product rule check on small polynomials with x+1
        q_f = [Fraction(1), Fraction(1)]
        pq = ref_poly_mul(p_f, q_f)
        dpq = exact_math_hardened.derivative([f_to_input(c) for c in pq])
        rhs = trim_f([
            (got[i] if i < len(got) else Fraction(0)) + (got[i - 1] if 0 <= i - 1 < len(got) else Fraction(0)) + (p_f[i] if i < len(p_f) else Fraction(0))
            for i in range(max(len(got) + 1, len(p_f)) + 1)
        ])
        assert dpq == rhs
        return dt

    run_suite("derivative", 200, check_derivative)

    # 5. polynomial_gcd (200 cases)
    def check_poly_gcd(idx: int) -> int:
        if idx < 10:
            a_in: list[str | int] = [0]
            b_in: list[str | int] = [0] if idx < 5 else [rand_rational(rng, 10, 4) for _ in range(3)]
        else:
            d_g = rng.randint(0, 4)
            g_true = [rand_rational(rng, 5, 3) for _ in range(d_g)] + [rng.randint(1, 5)]
            g_true_f = [to_fraction(x) for x in g_true]
            u_f = [to_fraction(rand_rational(rng, 5, 3)) for _ in range(rng.randint(0, 4))] + [Fraction(1)]
            v_f = [to_fraction(rand_rational(rng, 5, 3)) for _ in range(rng.randint(0, 4))] + [Fraction(1)]
            a_f = ref_poly_mul(g_true_f, u_f)
            b_f = ref_poly_mul(g_true_f, v_f)
            a_in = [f"{c.numerator}/{c.denominator}" if c.denominator != 1 else c.numerator for c in a_f]
            b_in = [f"{c.numerator}/{c.denominator}" if c.denominator != 1 else c.numerator for c in b_f]
        a_f = trim_f([to_fraction(x) for x in a_in])
        b_f = trim_f([to_fraction(x) for x in b_in])
        got, dt = timed_call(exact_math_hardened.polynomial_gcd, a_in, b_in)
        if not a_f and not b_f:
            assert got == []
        else:
            assert got and got[-1] == 1, f"GCD not monic: {got}"
            qa, ra = ref_poly_divmod(a_f, got)
            qb, rb = ref_poly_divmod(b_f, got)
            assert ra == [] and rb == []
            # Verify cofactors qa, qb are coprime
            assert exact_math_hardened.polynomial_gcd(
                [f_to_input(c) for c in qa],
                [f_to_input(c) for c in qb],
            ) in ([], [Fraction(1)])
        return dt

    run_suite("polynomial_gcd", 200, check_poly_gcd)

    # 6. congruence (200 small m<=500 full residue set + 50 large 10^75)
    def check_congruence(idx: int) -> int:
        if idx < 200:
            m = rng.randint(1, 500)
            a = rng.randint(-1000, 1000)
            b = rng.randint(-1000, 1000)
            got, dt = timed_call(math_expansion.congruence, a, b, m)
            brute = {x for x in range(m) if (a * x - b) % m == 0}
            if not brute:
                assert got is None
            else:
                assert got is not None
                x0, step = got
                assert 0 <= x0 < step and m % step == 0
                gen = {x0 + t * step for t in range(m // step)}
                assert gen == brute
        else:
            m = rng.randint(10**74, 10**75)
            a = rng.randint(-10**75, 10**75)
            if idx % 3 == 0:
                g = rng.randint(2, 1000)
                m = (m // g) * g
                a = (a // g) * g
                x_true = rng.randint(0, m - 1)
                b = (a * x_true) % m
            else:
                b = rng.randint(-10**75, 10**75)
            got, dt = timed_call(math_expansion.congruence, a, b, m)
            g = math.gcd(a, m)
            if b % g != 0:
                assert got is None
            else:
                assert got is not None
                x0, step = got
                assert step == m // g
                assert 0 <= x0 < step
                assert (a * x0 - b) % m == 0
                assert (a * (x0 + step) - b) % m == 0
        return dt

    run_suite("congruence", 250, check_congruence)

    # 7. integer_roots (200 cases, exact Horner evaluation across [-30, 30])
    def check_integer_roots(idx: int) -> int:
        roots_seed = [rng.randint(-25, 25) for _ in range(rng.randint(0, 4))]
        poly_f = [Fraction(rng.randint(1, 5), rng.randint(1, 3))]
        for r in roots_seed:
            poly_f = ref_poly_mul(poly_f, [Fraction(-r), Fraction(1)])
        if idx % 4 == 0:
            poly_f[0] += Fraction(1, 2)  # perturb to test non-integer roots
        p_in = [f"{c.numerator}/{c.denominator}" if c.denominator != 1 else c.numerator for c in poly_f]
        got, dt = timed_call(math_expansion.integer_roots, p_in, 30)
        expected = [x for x in range(-30, 31) if ref_poly_eval(poly_f, x) == 0]
        assert got == expected
        return dt

    run_suite("integer_roots", 200, check_integer_roots)

    # 8. recurrence (200 cases up to n=256)
    def check_recurrence(idx: int) -> int:
        k = (idx % 8) + 1
        n = 256 if idx < 20 else rng.randint(0, 256)
        init_in = [rand_rational(rng, 5, 3) for _ in range(k)]
        coeff_in = [rand_rational(rng, 3, 4) for _ in range(k)]
        got, dt = timed_call(math_expansion.recurrence, init_in, coeff_in, n)
        seq = [to_fraction(x) for x in init_in]
        cf = [to_fraction(x) for x in coeff_in]
        for t in range(k, n + 1):
            nxt = sum(cf[j] * seq[t - 1 - j] for j in range(k))
            seq.append(nxt)
        assert got == seq[n]
        return dt

    run_suite("recurrence", 200, check_recurrence)

    # 9. interpolate (200 cases, exact Newton basis evaluation)
    def check_interpolate(idx: int) -> int:
        m = (idx % 16) + 1
        xs_pool: set[Fraction] = set()
        xs_in: list[str | int] = []
        while len(xs_in) < m:
            cand = rand_rational(rng, 20, 4)
            cf = to_fraction(cand)
            if cf not in xs_pool:
                xs_pool.add(cf)
                xs_in.append(cand)
        ys_in = [rand_rational(rng, 20, 4) for _ in range(m)]
        xs_f = [to_fraction(x) for x in xs_in]
        ys_f = [to_fraction(y) for y in ys_in]
        got, dt = timed_call(math_expansion.interpolate, xs_in, ys_in)
        assert len(got) == m
        for x_i, y_i in zip(xs_f, ys_f):
            val = Fraction(0)
            basis = Fraction(1)
            for j, c_j in enumerate(got):
                val += c_j * basis
                basis *= (x_i - xs_f[j])
            assert val == y_i
        return dt

    run_suite("interpolate", 200, check_interpolate)

    # 10. horn (200 cases, minimal Herbrand model intersection over 2^n + trace check)
    def check_horn(idx: int) -> int:
        n_atoms = (idx % 9) + 2  # 2..10 atoms -> 2^n <= 1024
        atoms = [f"p{k}" for k in range(n_atoms)]
        n_facts = rng.randint(0, max(1, n_atoms // 3))
        facts = rng.sample(atoms, n_facts)
        n_rules = rng.randint(1, 15)
        rules = []
        for _ in range(n_rules):
            prem = rng.sample(atoms, rng.randint(0, min(3, n_atoms)))
            head = rng.choice(atoms)
            rules.append((prem, head))
        (known, trace), dt = timed_call(math_expansion.horn, facts, rules)
        # Minimal Herbrand model via intersection of all closed supersets of facts
        closed_models = []
        for mask in range(1 << n_atoms):
            subset = {atoms[k] for k in range(n_atoms) if (mask >> k) & 1}
            if not set(facts).issubset(subset):
                continue
            if all((head in subset) for prem, head in rules if set(prem).issubset(subset)):
                closed_models.append(subset)
        assert closed_models
        minimal_model = set.intersection(*closed_models)
        assert set(known) == minimal_model
        assert known == sorted(minimal_model)
        # Verify proof trace step-by-step
        sim_known = set(facts)
        for step_idx, head in trace:
            assert 0 <= step_idx < len(rules)
            prem, r_head = rules[step_idx]
            assert r_head == head
            assert head not in sim_known
            assert set(prem).issubset(sim_known)
            sim_known.add(head)
        assert sim_known == set(known)
        return dt

    run_suite("horn", 200, check_horn)

    # 11. dpll (200 cases, exhaustive 2^n truth-table + edge cases)
    def check_dpll(idx: int) -> int:
        if idx == 0:
            n, clauses = 0, []
        elif idx == 1:
            n, clauses = 0, [[]]
        elif idx == 2:
            # PHP(3, 2): 3 pigeons, 2 holes -> 6 vars: x_{i,j} = 2*i + j + 1
            n = 6
            clauses = [
                [1, 2], [3, 4], [5, 6],  # each pigeon in >=1 hole
                [-1, -3], [-1, -5], [-3, -5],  # hole 1 at most 1
                [-2, -4], [-2, -6], [-4, -6],  # hole 2 at most 1
            ]
        elif idx == 3:
            # Tautological & duplicate literal clauses
            n = 3
            clauses = [[1, -1], [2, 2], [-3, 1, -1], [3, -2]]
        else:
            n = rng.randint(1, 10)
            m_cl = rng.randint(1, min(40, 4 * n + 4))
            clauses = []
            for _ in range(m_cl):
                k_lit = rng.randint(1, min(3, n))
                vars_chosen = rng.sample(range(1, n + 1), k_lit)
                cl = [v if rng.random() < 0.5 else -v for v in vars_chosen]
                if idx % 7 == 0:
                    cl.append(cl[0])  # duplicate literal
                clauses.append(cl)

        got, dt = timed_call(math_expansion.dpll, n, clauses)

        def eval_clauses(assign: list[bool]) -> bool:
            for cl in clauses:
                if not any((assign[abs(lit) - 1] if lit > 0 else not assign[abs(lit) - 1]) for lit in cl):
                    return False
            return True

        sat_exists = any(eval_clauses(list(bits)) for bits in itertools.product([False, True], repeat=n))
        if not sat_exists:
            assert got is None
        else:
            assert got is not None and len(got) == n
            assert eval_clauses(got)
        return dt

    run_suite("dpll", 200, check_dpll)

    # 12. assignment (200 cases: n<=6 permutations + n=7..10 Hungarian)
    def check_assignment(idx: int) -> int:
        n = (idx % 10) + 1  # 1..10
        cost_in = [[rand_rational(rng, 20, 4) for _ in range(n)] for _ in range(n)]
        cost_f = [[to_fraction(x) for x in r] for r in cost_in]
        (got_val, got_perm), dt = timed_call(math_expansion.assignment, cost_in)
        assert len(got_perm) == n and set(got_perm) == set(range(n))
        assert sum(cost_f[i][got_perm[i]] for i in range(n)) == got_val
        if n <= 6:
            best = min(sum(cost_f[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        else:
            best = ref_hungarian_min(cost_f)
        assert got_val == best
        return dt

    run_suite("assignment", 200, check_assignment)

    # 13. exact_game_2x2 (300 cases, lower(p) == upper(q) exact Fraction minimax certificate)
    def check_game_2x2(idx: int) -> int:
        if idx < 10:
            # Degenerate / constant / pure-strategy edge cases
            presets = [
                [[0, 0], [0, 0]],
                [[5, 5], [5, 5]],
                [[1, 2], [3, 4]],
                [[4, 3], [2, 1]],
                [[1, -1], [-1, 1]],
                [[0, 1], [1, 0]],
                [[3, 3], [1, 2]],
                [[1, 2], [1, 3]],
                [[-5, 2], [4, -3]],
                [[1.5, -0.5], [-0.25, 2.25]],
            ]
            mat = presets[idx]
        else:
            mat = [
                [
                    rng.randint(-50, 50) if rng.random() < 0.5 else round(rng.uniform(-50, 50), 3)
                    for _ in range(2)
                ]
                for _ in range(2)
            ]
        got, dt = timed_call(alpha_solvers.exact_game_2x2, mat)
        assert got["status"] == "exact_equilibrium"
        assert got["gap_exact"] == "0"
        p = [Fraction(s) for s in got["row_policy_exact"]]
        q = [Fraction(s) for s in got["column_policy_exact"]]
        v_ex = Fraction(got["value_exact"])
        assert len(p) == 2 and sum(p) == 1 and all(x >= 0 for x in p)
        assert len(q) == 2 and sum(q) == 1 and all(y >= 0 for y in q)
        a = [[Fraction(x) for x in r] for r in mat]
        lower_p = min(p[0] * a[0][j] + p[1] * a[1][j] for j in range(2))
        upper_q = max(a[i][0] * q[0] + a[i][1] * q[1] for i in range(2))
        assert lower_p == v_ex == upper_q
        return dt

    run_suite("exact_game_2x2", 300, check_game_2x2)

    # 14. engine_improvements: queue_mmc, ramsey_pruned, resilience (50 cases each)
    def check_queue_mmc(idx: int) -> int:
        c = (idx % 8) + 1
        mu = rng.randint(2, 10)
        if idx % 5 == 0:
            lam = c * mu + rng.randint(0, 5)
            got, dt = timed_call(engine_improvements.queue_mmc, lam, mu, c)
            assert got["status"] == "ABSTAIN"
        else:
            lam = f"{rng.randint(1, c * mu * 3 - 1)}/3"
            got, dt = timed_call(engine_improvements.queue_mmc, lam, mu, c)
            assert got["status"] == "reference"
            lam_f, mu_f = Fraction(lam), Fraction(mu)
            rho = Fraction(got["rho"])
            assert rho == lam_f / (c * mu_f)
            assert Fraction(got["W"]) == Fraction(got["Wq"]) + Fraction(1, mu_f)
        return dt

    run_suite("queue_mmc", 50, check_queue_mmc)

    def check_ramsey_pruned(idx: int) -> int:
        n = (idx % 4) + 3  # 3, 4, 5, 6
        got, dt = timed_call(engine_improvements.ramsey_pruned, n)
        if n == 6:
            assert got["status"] == "EXHAUSTED"
            assert got["red_edges"] == []
        else:
            assert got["status"] == "COUNTEREXAMPLE"
            red = {tuple(e) for e in got["red_edges"]}
            for a, b, c in itertools.combinations(range(n), 3):
                es = ((a, b), (a, c), (b, c))
                assert not all(e in red for e in es), "Monochromatic red triangle"
                assert not all(e not in red for e in es), "Monochromatic blue triangle"
        return dt

    run_suite("ramsey_pruned", 20, check_ramsey_pruned)

    def check_resilience(idx: int) -> int:
        n = (idx % 12) + 2
        edges = [[i, j] for i in range(n) for j in range(i + 1, n) if rng.random() < 0.35]
        got, dt = timed_call(engine_improvements.resilience, n, edges)
        # Independent BFS component counter
        adj: list[set[int]] = [set() for _ in range(n)]
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)

        def comps(skip_v: int | None = None, skip_e: tuple[int, int] | None = None) -> int:
            seen = set() if skip_v is None else {skip_v}
            cnt = 0
            for s in range(n):
                if s in seen:
                    continue
                cnt += 1
                stack = [s]
                seen.add(s)
                while stack:
                    cur = stack.pop()
                    for nxt in adj[cur]:
                        if nxt in seen:
                            continue
                        if skip_e is not None and (min(cur, nxt), max(cur, nxt)) == skip_e:
                            continue
                        seen.add(nxt)
                        stack.append(nxt)
            return cnt

        base = comps()
        assert got["components"] == base
        assert got["articulation_points"] == [v for v in range(n) if comps(skip_v=v) > base]
        expected_bridges = [
            [u, v] for u in range(n) for v in sorted(adj[u]) if u < v and comps(skip_e=(u, v)) > base
        ]
        assert got["bridges"] == expected_bridges
        return dt

    run_suite("resilience", 50, check_resilience)

    return suites, total_cases


def main() -> int:
    t_start = time.perf_counter_ns()

    rng = random.Random(SEED)
    defects = audit_defects()
    suites, total_cases = run_certificates(rng)

    overall_peak_bytes = max((s["tracemalloc_peak_bytes"] for s in suites.values()), default=0)
    total_elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0

    # Check registry.json existence & schema
    registry_path = ALPHA_DIR / "registry.json"
    registry_data = json.loads(registry_path.read_text(encoding="utf-8"))

    payload = {
        "audit": "V2 Track B Alpha Exact Math Audit",
        "upstream_commit": UPSTREAM_COMMIT,
        "python_version": platform.python_version(),
        "seed": SEED,
        "sympy_used": False,
        "total_certificate_cases": total_cases,
        "all_certificates_passed": all(s["failed"] == 0 for s in suites.values()),
        "overall_elapsed_ms": round(total_elapsed_ms, 3),
        "overall_tracemalloc_peak_bytes": overall_peak_bytes,
        "registry_summary": {
            "release_status": registry_data.get("release_status"),
            "frozen_bounty_tag": registry_data.get("frozen_bounty_tag"),
            "implementation_import_status": registry_data.get("implementation_import_status"),
            "benchmark_execution_target": registry_data.get("benchmark_execution_target"),
        },
        "defects": defects,
        "suites": suites,
    }

    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Python {platform.python_version()} | Seed={SEED} | TotalCases={total_cases} | Elapsed={total_elapsed_ms:.2f}ms | PeakMem={overall_peak_bytes}B")
    for name, st in suites.items():
        print(
            f"  {name:16s}: {st['passed']}/{st['count']} PASS | "
            f"median={st['median_ns']}ns p95={st['p95_ns']}ns max={st['max_ns']}ns peak={st['tracemalloc_peak_bytes']}B"
        )
    print(f"JSON written to: {OUTPUT_JSON}")
    return 0 if payload["all_certificates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
