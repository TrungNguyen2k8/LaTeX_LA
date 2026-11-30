"""Exact Fraction and NumPy verification for Chapter 3 Exercises 2, 9, and 11.

Verifies all rational and floating-point computations, asserts exact parity
between exact arithmetic and IEEE-754 NumPy arrays, and prints results
rounded strictly to 3 decimal places.

Uses only NumPy and Python standard library (fractions, math).
"""

from fractions import Fraction
import math
import numpy as np


def mat_vec_frac(mat, vec):
    """Exact matrix-vector product over Fraction."""
    return [
        sum(mat[i][j] * vec[j] for j in range(len(vec)))
        for i in range(len(mat))
    ]


def vec_add_frac(u, v):
    """Exact vector addition over Fraction."""
    return [a + b for a, b in zip(u, v)]


def vec_scale_frac(scalar, v):
    """Exact scalar-vector product over Fraction."""
    return [scalar * a for a in v]


def fmt_frac_list(vec):
    """Format a list of Fractions cleanly."""
    return "[" + ", ".join(str(x) for x in vec) + "]"


def fmt_float_list(vec, decimals=3, signed=False):
    """Format a vector strictly to ``decimals`` decimal places."""
    fmt = f"{{:+.{decimals}f}}" if signed else f"{{:.{decimals}f}}"
    items = []
    for x in vec:
        val = float(x)
        if abs(val) < 1e-12:
            val = 0.0
        items.append(fmt.format(val))
    return "[" + ", ".join(items) + "]"


def verify_ex2():
    """Exercise 2: Spectral radius of A = [[1, 0, 0], [2, 0, 1], [0, 1, 2]]."""
    a_mat = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
    exact_eigs = sorted([1.0, 1.0 + math.sqrt(2.0), 1.0 - math.sqrt(2.0)])
    num_eigs = sorted(np.real_if_close(np.linalg.eigvals(a_mat), tol=1e-12))
    assert np.allclose(exact_eigs, num_eigs, atol=1e-12)
    rho = max(abs(e) for e in exact_eigs)
    assert abs(rho - (1.0 + math.sqrt(2.0))) < 1e-12

    print("=== EXERCISE 2: SPECTRAL RADIUS ===")
    print(f"Exact eigenvalues (sorted): {fmt_float_list(exact_eigs, 3)}")
    print(f"Spectral radius rho(A)    : {rho:.3f}")


def verify_ex9():
    """Exercise 9: Six-marmot dominance network (Parts a, b, c)."""
    labels = ["v10", "v11", "v12", "v13", "v14", "v15"]
    idx = {lbl: i for i, lbl in enumerate(labels)}
    weighted_edges = [
        ("v10", "v14", 3),
        ("v12", "v13", 15),
        ("v12", "v14", 12),
        ("v12", "v15", 15),
        ("v13", "v10", 6),
        ("v13", "v11", 11),
        ("v14", "v13", 10),
        ("v14", "v15", 14),
        ("v15", "v11", 10),
    ]

    n = len(labels)
    a_frac = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    net_diff = [Fraction(0) for _ in range(n)]
    total_inter = [Fraction(0) for _ in range(n)]
    for u, v, w in weighted_edges:
        iu, iv = idx[u], idx[v]
        a_frac[iu][iv] = Fraction(1)
        net_diff[iu] += w
        net_diff[iv] -= w
        total_inter[iu] += w
        total_inter[iv] += w

    s_vec = [net_diff[i] / total_inter[i] for i in range(n)]
    expected_s = [
        Fraction(-1, 3), Fraction(-1), Fraction(1),
        Fraction(-4, 21), Fraction(3, 13), Fraction(-19, 39),
    ]
    assert s_vec == expected_s, f"Unexpected S: {s_vec}"

    m_frac = [
        [
            a_frac[i][j] + (Fraction(1) if i == j else Fraction(0))
            for j in range(n)
        ]
        for i in range(n)
    ]
    ms = mat_vec_frac(m_frac, s_vec)
    m2s = mat_vec_frac(m_frac, ms)
    r2 = vec_add_frac(s_vec, ms)
    r3 = vec_add_frac(r2, m2s)

    assert ms == [
        Fraction(-4, 39), Fraction(-1), Fraction(151, 273),
        Fraction(-32, 21), Fraction(-122, 273), Fraction(-58, 39),
    ]
    assert m2s == [
        Fraction(-50, 91), Fraction(-1), Fraction(-61, 21),
        Fraction(-239, 91), Fraction(-944, 273), Fraction(-97, 39),
    ]
    assert r2 == [
        Fraction(-17, 39), Fraction(-2), Fraction(424, 273),
        Fraction(-12, 7), Fraction(-59, 273), Fraction(-77, 39),
    ]
    assert r3 == [
        Fraction(-269, 273), Fraction(-3), Fraction(-123, 91),
        Fraction(-395, 91), Fraction(-1003, 273), Fraction(-58, 13),
    ]

    # Cross-check against NumPy floating point
    m_np = np.array([[float(x) for x in row] for row in m_frac])
    s_np = np.array([float(x) for x in s_vec])
    r2_np = s_np + m_np @ s_np
    r3_np = r2_np + (m_np @ m_np) @ s_np
    assert np.allclose(r2_np, [float(x) for x in r2], atol=1e-12)
    assert np.allclose(r3_np, [float(x) for x in r3], atol=1e-12)

    order_b = sorted(range(n), key=lambda i: -r2[i])
    order_c = sorted(range(n), key=lambda i: -r3[i])
    rank_b_str = " > ".join(labels[i] for i in order_b)
    rank_c_str = " > ".join(labels[i] for i in order_c)
    assert rank_b_str == "v12 > v14 > v10 > v13 > v15 > v11"
    assert rank_c_str == "v10 > v12 > v11 > v14 > v13 > v15"

    print("\n=== EXERCISE 9: MARMOT DOMINANCE ===")
    print(f"S   exact : {fmt_frac_list(s_vec)}")
    print(f"S   3dp   : {fmt_float_list(s_vec, 3)}")
    print(f"MS  exact : {fmt_frac_list(ms)}")
    print(f"MS  3dp   : {fmt_float_list(ms, 3)}")
    print(f"M2S exact : {fmt_frac_list(m2s)}")
    print(f"M2S 3dp   : {fmt_float_list(m2s, 3)}")
    print(f"R2  exact : {fmt_frac_list(r2)}")
    print(f"R2  3dp   : {fmt_float_list(r2, 3)}")
    print(f"Rank (b)  : {rank_b_str}")
    print(f"R3  exact : {fmt_frac_list(r3)}")
    print(f"R3  3dp   : {fmt_float_list(r3, 3)}")
    print(f"Rank (c)  : {rank_c_str}")


def verify_ex11():
    """Exercise 11: Weighted generational ranking (1/N vs equal) & stability."""
    teams = ["FL", "TN", "KY", "GA", "MIZ", "SC", "VAN"]
    a_star_int = [
        [1, 1, 1, 0, 0, 1, 0],
        [1, 1, 0, 1, 0, 1, 0],
        [1, 0, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 0, 1, 1],
        [0, 0, 1, 0, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 0, 1],
    ]
    a_star_frac = [[Fraction(x) for x in row] for row in a_star_int]
    s_vec = [
        Fraction(50, 3), Fraction(-40, 3), Fraction(-6),
        Fraction(35, 2), Fraction(-3), Fraction(-6), Fraction(-17, 2),
    ]
    assert s_vec == [
        Fraction(c, 6) for c in (100, -80, -36, 105, -18, -36, -51)
    ]

    # Exact iterates (A^*)^i S for i = 0..5
    iterates = [s_vec]
    for _ in range(5):
        iterates.append(mat_vec_frac(a_star_frac, iterates[-1]))

    expected_num6 = [
        (100, -80, -36, 105, -18, -36, -51),
        (-52, 89, 115, -98, -141, 35, 36),
        (187, -26, -141, 177, 45, -52, -203),
        (-32, 286, 216, -245, -351, 190, 19),
        (660, 199, -222, 466, 74, 64, -577),
        (701, 1389, 1042, -70, -661, 1241, -37),
    ]
    for i, exp in enumerate(expected_num6):
        assert iterates[i] == [Fraction(c, 6) for c in exp], f"Mismatch at i={i}"

    def weighted_sum(n_steps):
        tot = list(iterates[0])
        for i in range(1, n_steps + 1):
            tot = vec_add_frac(tot, vec_scale_frac(Fraction(1, i), iterates[i]))
        return tot

    def equal_sum(n_steps):
        tot = list(iterates[0])
        for i in range(1, n_steps + 1):
            tot = vec_add_frac(tot, iterates[i])
        return tot

    r4, r5 = weighted_sum(4), weighted_sum(5)
    e4, e5 = equal_sum(4), equal_sum(5)

    # Cross-check with NumPy and spectral radius / Perron eigenvector
    a_np = np.array(a_star_int, dtype=float)
    s_np = np.array([float(x) for x in s_vec])
    assert np.all(np.linalg.matrix_power(a_np, 3) > 0), "A_SEC^* must be primitive at power 3."

    evals, evecs = np.linalg.eigh(a_np)
    idx_desc = np.argsort(-evals)
    evals_desc = evals[idx_desc]
    rho = float(evals_desc[0])
    v1 = evecs[:, idx_desc[0]]
    if np.sum(v1) < 0:
        v1 = -v1
    assert np.all(v1 > 0)
    c1 = float(v1 @ s_np)
    assert c1 > 0

    r4_np = s_np + sum((1.0 / i) * (np.linalg.matrix_power(a_np, i) @ s_np) for i in range(1, 5))
    r5_np = s_np + sum((1.0 / i) * (np.linalg.matrix_power(a_np, i) @ s_np) for i in range(1, 6))
    e4_np = sum(np.linalg.matrix_power(a_np, i) @ s_np for i in range(5))
    e5_np = sum(np.linalg.matrix_power(a_np, i) @ s_np for i in range(6))
    assert np.allclose(r4_np, [float(x) for x in r4], atol=1e-11)
    assert np.allclose(r5_np, [float(x) for x in r5], atol=1e-11)
    assert np.allclose(e4_np, [float(x) for x in e4], atol=1e-11)
    assert np.allclose(e5_np, [float(x) for x in e5], atol=1e-11)

    asymp_order = " > ".join(teams[i] for i in np.argsort(-v1))
    assert asymp_order == "SC > KY > GA > FL > TN > MIZ > VAN"

    print("\n=== EXERCISE 11: WEIGHTED SPORTS RANKING ===")
    print(f"rho(A_SEC^*) = {rho:.3f}, all eigenvalues = {fmt_float_list(evals_desc, 3)}")
    print(f"Perron unit v1 = {fmt_float_list(v1, 3)}, c1 = v1^T S = {c1:.3f}")
    print(f"Asymptotic ranking: {asymp_order}")

    rk_r4 = {i: 1 + sum(1 for j in range(7) if r4[j] > r4[i]) for i in range(7)}
    rk_r5 = {i: 1 + sum(1 for j in range(7) if r5[j] > r5[i]) for i in range(7)}
    rk_e4 = {i: 1 + sum(1 for j in range(7) if e4[j] > e4[i]) for i in range(7)}
    rk_e5 = {i: 1 + sum(1 for j in range(7) if e5[j] > e5[i]) for i in range(7)}

    header = f"{'Team':<5} {'R4 (1/i)':>14} {'R5 (1/i)':>14} {'E4 (Equal)':>14} {'E5 (Equal)':>14}"
    print(header)
    print("-" * len(header))
    for i in sorted(range(7), key=lambda k: -r4[k]):
        print(
            f"{teams[i]:<5} "
            f"{float(r4[i]):7.3f} (#{rk_r4[i]})   "
            f"{float(r5[i]):7.3f} (#{rk_r5[i]})   "
            f"{float(e4[i]):7.3f} (#{rk_e4[i]})   "
            f"{float(e5[i]):7.3f} (#{rk_e5[i]})"
        )


def main():
    verify_ex2()
    verify_ex9()
    verify_ex11()


if __name__ == "__main__":
    main()
