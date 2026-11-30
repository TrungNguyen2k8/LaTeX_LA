"""Reproducible computational examples and invariant verification for Chapter 2.

Uses fixed seed ``np.random.default_rng(2026)`` to generate original small
and 10x10 examples for Sections 2.1-2.6 (replacing textbook examples), checks
all mathematical invariants with assertions, and prints outputs to 3 decimal
places.

Uses only NumPy and Python standard library.
"""

import numpy as np


def format_vec(vec, decimals=3, signed=False):
    """Format a 1D array cleanly to ``decimals`` decimal places."""
    arr = np.real_if_close(np.asarray(vec), tol=1e-12)
    fmt = f"{{:+.{decimals}f}}" if signed else f"{{:.{decimals}f}}"
    items = []
    for x in arr:
        val = float(np.real(x))
        if abs(val) < 1e-12:
            val = 0.0
        items.append(fmt.format(val))
    return "[" + ", ".join(items) + "]"


def format_latex_matrix(mat, is_int=False, decimals=3):
    """Return a clean LaTeX pmatrix string for a 2D array."""
    rows = []
    for row in mat:
        if is_int:
            rows.append(" & ".join(str(int(round(x))) for x in row))
        else:
            rows.append(" & ".join(f"{float(x):.{decimals}f}" for x in row))
    body = " \\\\\n  ".join(rows)
    return f"\\begin{{pmatrix}}\n  {body}\n\\end{{pmatrix}}"


def format_latex_truncated(mat, is_int=False, decimals=3):
    """Return a 3x3 top-left + last-row/col truncated LaTeX pmatrix."""
    def fmt_val(v):
        return str(int(round(v))) if is_int else f"{float(v):.{decimals}f}"

    lines = []
    for r in (0, 1, 2):
        cells = [fmt_val(mat[r, c]) for c in (0, 1, 2)] + [
            r"\cdots", fmt_val(mat[r, -1])
        ]
        lines.append(" & ".join(cells))
    lines.append(r"\vdots & \vdots & \vdots & \ddots & \vdots")
    last_cells = [fmt_val(mat[-1, c]) for c in (0, 1, 2)] + [
        r"\cdots", fmt_val(mat[-1, -1])
    ]
    lines.append(" & ".join(last_cells))
    body = " \\\\\n  ".join(lines)
    return f"\\begin{{pmatrix}}\n  {body}\n\\end{{pmatrix}}"


def build_random_connected_graph(rng, n=10, p=0.35):
    """Generate a random undirected unweighted connected graph via Erdos-Renyi."""
    while True:
        upper = np.triu(rng.random((n, n)) < p, k=1).astype(int)
        adj = upper + upper.T
        deg = np.diag(adj.sum(axis=1))
        lap = deg - adj
        evals = np.linalg.eigvalsh(lap)
        if evals[1] > 1e-8:
            return adj


def build_random_tournament(rng, n, extra_pairs=None):
    """Generate a connected random tournament with integer match scores."""
    # Random spanning tree guarantees graph connectivity
    perm = rng.permutation(n)
    pairs = set()
    for k in range(1, n):
        u, v = int(perm[k - 1]), int(perm[k])
        pairs.add((min(u, v), max(u, v)))

    # Add random additional pairings
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    remaining = [pair for pair in all_pairs if pair not in pairs]
    if extra_pairs is None:
        extra_pairs = max(1, len(remaining) // 2)
    chosen_idx = rng.choice(
        len(remaining), size=min(extra_pairs, len(remaining)), replace=False
    )
    for idx in sorted(chosen_idx):
        pairs.add(remaining[int(idx)])

    matches = []
    for u, v in sorted(pairs):
        while True:
            s1 = int(rng.integers(7, 39))
            s2 = int(rng.integers(7, 39))
            if s1 != s2:
                break
        matches.append((u, s1, v, s2))
    return matches


def check_primitivity(mat):
    """Return smallest p >= 1 with mat^p > 0 entrywise (up to n^2)."""
    n = mat.shape[0]
    cur = mat.copy()
    for p in range(1, n * n + 1):
        if np.all(cur > 1e-12):
            return p
        cur = cur @ mat
    raise AssertionError("Matrix is not primitive within n^2 steps.")


def analyze_tournament(label, teams, matches):
    """Run Sections 2.3-2.6 models and assert all mathematical invariants."""
    n = len(teams)
    a_win = np.zeros((n, n), dtype=float)
    w_mat = np.zeros((n, n), dtype=float)
    games = np.zeros((n, n), dtype=float)
    wins = np.zeros(n, dtype=float)
    losses = np.zeros(n, dtype=float)
    pts_for = np.zeros(n, dtype=float)
    pts_against = np.zeros(n, dtype=float)

    for i, s_i, j, s_j in matches:
        w_mat[i, j] += s_i
        w_mat[j, i] += s_j
        games[i, j] += 1.0
        games[j, i] += 1.0
        pts_for[i] += s_i
        pts_against[i] += s_j
        pts_for[j] += s_j
        pts_against[j] += s_i
        if s_i > s_j:
            a_win[i, j] += 1.0
            wins[i] += 1.0
            losses[j] += 1.0
        else:
            a_win[j, i] += 1.0
            wins[j] += 1.0
            losses[i] += 1.0

    # Sec 2.3: Average Net-Score & 3-Generation Ranking
    n_played = games.sum(axis=1)
    s_vec = (pts_for - pts_against) / n_played
    a_star = a_win + a_win.T + np.eye(n)
    r2_vec = sum(np.linalg.matrix_power(a_star, m) @ s_vec for m in range(3))

    # Sec 2.4: Undamped and Damped (h = 0.85) Score-Ratio Perron-Frobenius
    a_eig = np.zeros((n, n), dtype=float)
    a_damp = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            denom = w_mat[i, j] + w_mat[j, i]
            if denom > 0.0:
                a_eig[i, j] = w_mat[i, j] / denom
            a_damp[i, j] = 0.85 * (w_mat[i, j] + 1.0) / (denom + 2.0)

    prim_p = check_primitivity(a_eig)
    evals, evecs = np.linalg.eig(a_eig)
    idx_dom = int(np.argmax(np.real(evals)))
    lam_pf = float(np.real(evals[idx_dom]))
    v_pf = np.real(evecs[:, idx_dom])
    if np.sum(v_pf) < 0:
        v_pf = -v_pf
    assert np.all(v_pf > 0.0), "Perron eigenvector must be strictly positive."
    v_pf_l2 = v_pf / np.linalg.norm(v_pf)
    v_pf_l1 = v_pf / np.sum(v_pf)

    evals_d, evecs_d = np.linalg.eig(a_damp)
    idx_d = int(np.argmax(np.real(evals_d)))
    lam_damp = float(np.real(evals_d[idx_d]))
    v_damp = np.real(evecs_d[:, idx_d])
    if np.sum(v_damp) < 0:
        v_damp = -v_damp
    v_damp_l2 = v_damp / np.linalg.norm(v_damp)

    # Sec 2.5: Colley System (C r = b)
    lap = np.diag(n_played) - games
    c_mat = 2.0 * np.eye(n) + lap
    b_vec = 1.0 + 0.5 * (wins - losses)
    assert np.allclose(c_mat, c_mat.T), "Colley matrix must be symmetric."
    for i in range(n):
        off_diag = np.sum(np.abs(c_mat[i, :])) - abs(c_mat[i, i])
        assert abs(c_mat[i, i]) > off_diag, "Colley must be strictly diag dom."
    c_evals = np.linalg.eigvalsh(c_mat)
    assert np.min(c_evals) >= 2.0 - 1e-9, "min eigenvalue(C) must be >= 2."
    r_colley = np.linalg.solve(c_mat, b_vec)
    assert np.allclose(c_mat @ r_colley, b_vec)
    assert abs(np.mean(r_colley) - 0.5) < 1e-9

    # Sec 2.6: Massey System (M = X^T X = L, modified M_tilde r = p_tilde)
    x_rows = []
    y_vals = []
    for i, s_i, j, s_j in matches:
        row = np.zeros(n, dtype=float)
        row[i] = 1.0
        row[j] = -1.0
        x_rows.append(row)
        y_vals.append(float(s_i - s_j))
    x_mat = np.vstack(x_rows)
    m_mat = x_mat.T @ x_mat
    p_vec = x_mat.T @ np.array(y_vals, dtype=float)
    assert np.allclose(m_mat, lap), "X^T X must equal schedule Laplacian L."
    assert np.linalg.matrix_rank(m_mat) == n - 1, "rank(M) must be n - 1."

    m_tilde = m_mat.copy()
    m_tilde[-1, :] = 1.0
    p_tilde = p_vec.copy()
    p_tilde[-1] = 0.0
    det_m_tilde = float(np.linalg.det(m_tilde))
    assert abs(det_m_tilde) > 1e-9, "Modified Massey matrix must be invertible."
    r_massey = np.linalg.solve(m_tilde, p_tilde)
    assert abs(np.sum(r_massey)) < 1e-9, "Massey ratings must sum to zero."
    assert np.allclose(m_mat @ r_massey, p_vec), "M r = p must hold."

    print(f"\n=== TOURNAMENT {label} ({n} teams, {len(matches)} matches) ===")
    print("Matches:", matches)
    print(f"Sec 2.3 Avg Net-Score S   : {format_vec(s_vec, 3, signed=True)}")
    print(f"Sec 2.3 3-Gen R_2         : {format_vec(r2_vec, 3, signed=True)}")
    print(
        f"Sec 2.4 Undamped PF       : prim_p={prim_p}, "
        f"lambda_PF={lam_pf:.3f}, L2={format_vec(v_pf_l2, 3)}, "
        f"L1={format_vec(v_pf_l1, 3)}"
    )
    print(
        f"Sec 2.4 Damped PF (h=0.85): lambda_PF={lam_damp:.3f}, "
        f"L2={format_vec(v_damp_l2, 3)}"
    )
    print(
        f"Sec 2.5 Colley            : min_eig(C)={np.min(c_evals):.3f}, "
        f"mean(r)={np.mean(r_colley):.3f}, r={format_vec(r_colley, 3)}"
    )
    print(
        f"Sec 2.6 Massey            : rank(M)={n - 1}, "
        f"det(M_tilde)={det_m_tilde:.3f}, r={format_vec(r_massey, 3, signed=True)}"
    )
    return {
        "a_win": a_win,
        "a_star": a_star,
        "a_eig": a_eig,
        "c_mat": c_mat,
        "b_vec": b_vec,
        "m_mat": m_mat,
        "m_tilde": m_tilde,
        "p_vec": p_vec,
        "s_vec": s_vec,
        "r2_vec": r2_vec,
        "v_pf_l2": v_pf_l2,
        "v_damp_l2": v_damp_l2,
        "r_colley": r_colley,
        "r_massey": r_massey,
        "lam_pf": lam_pf,
        "lam_damp": lam_damp,
        "det_m_tilde": det_m_tilde,
    }


def main():
    rng = np.random.default_rng(2026)

    # --- SECTION 2.1: Graphs, Degrees, Handshaking, Walks ---
    print("=== SECTION 2.1: GRAPHS & ADJACENCY MATRICES ===")
    # 1. Original 4-vertex directed unweighted graph (matches fig_2.1.py)
    a21_dir = np.array([
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
    ], dtype=int)
    in_deg = a21_dir.sum(axis=0)
    out_deg = a21_dir.sum(axis=1)
    assert int(in_deg.sum()) == int(out_deg.sum()) == 6
    print(f"A21_dir in-degrees : {in_deg.tolist()}, sum={int(in_deg.sum())}")
    print(f"A21_dir out-degrees: {out_deg.tolist()}, sum={int(out_deg.sum())}")

    # 2. Original 4-node weighted network N1-N4 (matches fig_2.2.py)
    a21_w = np.array([
        [0, 4, 0, 2],
        [4, 0, 3, 5],
        [0, 3, 0, 1],
        [2, 5, 1, 0],
    ], dtype=int)
    assert np.array_equal(a21_w, a21_w.T)
    a21_u = (a21_w > 0).astype(int)
    deg_4 = a21_u.sum(axis=1)
    assert int(deg_4.sum()) == 2 * 5
    print(f"A21_w degrees: {deg_4.tolist()}, Handshaking sum={int(deg_4.sum())} = 2*5")

    # 3. Seeded 10x10 connected random graph A_10 (p = 0.35)
    a_10 = build_random_connected_graph(rng, n=10, p=0.35)
    deg_10 = a_10.sum(axis=1)
    edges_10 = int(deg_10.sum()) // 2
    assert int(deg_10.sum()) == 2 * edges_10
    a_10_sq = a_10 @ a_10
    a_10_sum2 = a_10 + a_10_sq
    print(f"A_10 edges={edges_10}, degrees={deg_10.tolist()}, sum(deg)={int(deg_10.sum())}")
    print("A_10 full LaTeX:\n" + format_latex_matrix(a_10, is_int=True))
    print("A_10 truncated LaTeX:\n" + format_latex_truncated(a_10, is_int=True))
    print("A_10^2 truncated LaTeX:\n" + format_latex_truncated(a_10_sq, is_int=True))
    print("A_10^2 full LaTeX:\n" + format_latex_matrix(a_10_sq, is_int=True))
    print("A_10 + A_10^2 truncated LaTeX:\n" + format_latex_truncated(a_10_sum2, is_int=True))
    print("A_10 + A_10^2 full LaTeX:\n" + format_latex_matrix(a_10_sum2, is_int=True))

    # --- SECTION 2.2: Eigenvalues, Laplacians, Fiedler, PSD, Rayleigh-Ritz ---
    print("\n=== SECTION 2.2: EIGENVALUES, LAPLACIANS & RAYLEIGH-RITZ ===")
    b_mat = np.array([[3.0, 1.0], [2.0, 2.0]])
    b_evals = np.real_if_close(np.linalg.eigvals(b_mat), tol=1e-12)
    b_rho = float(np.max(np.abs(b_evals)))
    assert np.allclose(sorted(b_evals), [1.0, 4.0])
    assert abs(b_rho - 4.0) < 1e-12
    assert np.allclose(b_mat @ np.array([1.0, 1.0]), [4.0, 4.0])
    assert np.allclose(b_mat @ np.array([1.0, -2.0]), [1.0, -2.0])
    assert np.allclose(b_mat @ np.array([2.0, 1.0]), [7.0, 6.0])
    print(f"B eigenvalues: {format_vec(np.sort(b_evals)[::-1], 3)}, rho(B)={b_rho:.3f}")
    print(f"B(1,1)^T = {format_vec(b_mat @ [1, 1], 3)}, B(2,1)^T = {format_vec(b_mat @ [2, 1], 3)}")

    # 4x4 Laplacian L_4 & normalized Laplacian from A21_u
    d_4 = np.diag(deg_4.astype(float))
    l_4 = d_4 - a21_u.astype(float)
    d_4_inv_sqrt = np.diag(1.0 / np.sqrt(deg_4.astype(float)))
    ln_4 = d_4_inv_sqrt @ l_4 @ d_4_inv_sqrt
    evals_l4, evecs_l4 = np.linalg.eigh(l_4)
    evals_ln4, _ = np.linalg.eigh(ln_4)
    assert evals_l4[1] > 1e-8 and evals_ln4[1] > 1e-8
    fvec_4 = evecs_l4[:, 1]
    if fvec_4[0] < 0:
        fvec_4 = -fvec_4
    print(f"L_4 eigenvalues : {format_vec(evals_l4, 3)}, Fiedler={evals_l4[1]:.3f}, v2={format_vec(fvec_4, 3)}")
    print(f"L_4 norm evals  : {format_vec(evals_ln4, 3)}, Fiedler={evals_ln4[1]:.3f}")
    print("L_4 LaTeX:\n" + format_latex_matrix(l_4, is_int=True))

    # 10x10 Laplacian L_10 & normalized Laplacian L_norm_10
    d_10 = np.diag(deg_10.astype(float))
    l_10 = d_10 - a_10.astype(float)
    d_10_inv_sqrt = np.diag(1.0 / np.sqrt(deg_10.astype(float)))
    ln_10 = d_10_inv_sqrt @ l_10 @ d_10_inv_sqrt
    evals_l10, evecs_l10 = np.linalg.eigh(l_10)
    evals_ln10, _ = np.linalg.eigh(ln_10)
    assert abs(evals_l10[0]) < 1e-10
    assert evals_l10[1] > 1e-8 and evals_ln10[1] > 1e-8
    fiedler_vec10 = evecs_l10[:, 1]
    if fiedler_vec10[0] < 0:
        fiedler_vec10 = -fiedler_vec10
    # Quadratic form PSD and Rayleigh-Ritz verification
    x_test = rng.normal(size=(50, 10))
    for x in x_test:
        rq = float((x @ l_10 @ x) / (x @ x))
        assert rq >= -1e-12, "Laplacian must be positive semidefinite."
        assert evals_l10[0] - 1e-9 <= rq <= evals_l10[-1] + 1e-9
    x_sample = np.array([1.0, -1.0, 2.0, 0.0, -1.0, 1.0, 0.5, -0.5, 1.0, -2.0])
    rq_sample = float((x_sample @ l_10 @ x_sample) / (x_sample @ x_sample))
    l10_min = 0.0 if abs(evals_l10[0]) < 1e-12 else float(evals_l10[0])
    print(f"L_10 eigenvalues : {format_vec(evals_l10, 3)}")
    print(f"L_10 rho={evals_l10[-1]:.3f}, Fiedler lambda_2={evals_l10[1]:.3f}")
    print(f"L_10 Fiedler vec : {format_vec(fiedler_vec10, 3)}")
    print(f"LN_10 eigenvalues: {format_vec(evals_ln10, 3)}, Fiedler={evals_ln10[1]:.3f}")
    print(f"Sample Rayleigh quotient R(x_sample) = {rq_sample:.3f} in [{l10_min:.3f}, {evals_l10[-1]:.3f}]")
    print("L_10 truncated LaTeX:\n" + format_latex_truncated(l_10, is_int=True))
    print("L_10 full LaTeX:\n" + format_latex_matrix(l_10, is_int=True))
    print("LN_10 truncated LaTeX:\n" + format_latex_truncated(ln_10, is_int=False, decimals=3))
    print("LN_10 full LaTeX:\n" + format_latex_matrix(ln_10, is_int=False, decimals=3))

    # --- SECTIONS 2.3-2.6: Random 4-team and 10-team Connected Tournaments ---
    m4 = build_random_tournament(rng, n=4, extra_pairs=2)
    m10 = build_random_tournament(rng, n=10, extra_pairs=17)
    res_4 = analyze_tournament("4-TEAM RANDOM", ["T1", "T2", "T3", "T4"], m4)
    print("\n--- 4-TEAM TOURNAMENT MATRICES ---")
    print("A_win_4:\n" + format_latex_matrix(res_4["a_win"], is_int=True))
    print("A_star_4:\n" + format_latex_matrix(res_4["a_star"], is_int=True))
    print("A_eig_4:\n" + format_latex_matrix(res_4["a_eig"], decimals=3))
    print("Colley C_4:\n" + format_latex_matrix(res_4["c_mat"], is_int=True))
    print(f"Colley b_4: {format_vec(res_4['b_vec'], 3)}")
    print("Massey M_4:\n" + format_latex_matrix(res_4["m_mat"], is_int=True))
    print(f"Massey p_4: {format_vec(res_4['p_vec'], 3, signed=True)}")
    print("Massey M_tilde_4:\n" + format_latex_matrix(res_4["m_tilde"], is_int=True))

    res_10 = analyze_tournament(
        "10-TEAM RANDOM", [f"T{i}" for i in range(1, 11)], m10
    )
    print("\n--- 10-TEAM TOURNAMENT MATRICES (FOR CH 2 & APPENDIX B) ---")
    print("A_win truncated (10x10):\n" + format_latex_truncated(res_10["a_win"], is_int=True))
    print("A_win (10x10):\n" + format_latex_matrix(res_10["a_win"], is_int=True))
    print("A_star truncated (10x10):\n" + format_latex_truncated(res_10["a_star"], is_int=True))
    print("A_star (10x10):\n" + format_latex_matrix(res_10["a_star"], is_int=True))
    print("A_eig truncated (10x10):\n" + format_latex_truncated(res_10["a_eig"], decimals=3))
    print("A_eig (10x10):\n" + format_latex_matrix(res_10["a_eig"], decimals=3))
    print("Colley C truncated (10x10):\n" + format_latex_truncated(res_10["c_mat"], is_int=True))
    print("Colley C (10x10):\n" + format_latex_matrix(res_10["c_mat"], is_int=True))
    print(f"Colley b (10): {format_vec(res_10['b_vec'], 3)}")
    print("Massey M truncated (10x10):\n" + format_latex_truncated(res_10["m_mat"], is_int=True))
    print("Massey M (10x10):\n" + format_latex_matrix(res_10["m_mat"], is_int=True))
    print(f"Massey p (10): {format_vec(res_10['p_vec'], 3, signed=True)}")


if __name__ == "__main__":
    main()
