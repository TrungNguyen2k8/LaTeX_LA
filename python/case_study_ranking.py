"""Computational reproduction, extension, and sensitivity analysis for
matrix-based sports ranking methods (Chapter 4).

Standardizes Average Net-Score (S_i = sum_j s_ij / n_i) and 3-Generation
ranking (R_2 = sum_{m=0}^2 (A^*)^m S) to match Chapters 2 and 3, adds damped
Perron-Frobenius checks (h = 0.85 and h = 1.0) and the Massey method, and
exports compact vector figures for Chapter 4.

Uses only accepted libraries: NumPy and Matplotlib (plus Python stdlib).
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_ranks(values):
    """Return 1-based competition ranks (higher value = better rank)."""
    rounded = np.round(np.asarray(values, dtype=float), 9)
    return np.array([1 + int(np.sum(rounded > val)) for val in rounded])


def _perron_eigenvector(mat):
    """Compute dominant eigenvalue, spectral gap, and L2 unit eigenvector."""
    eigvals, eigvecs = np.linalg.eig(mat)
    mags = np.abs(eigvals)
    order = np.argsort(-mags)
    lam_max = float(np.real(eigvals[order[0]]))
    gap = float(mags[order[0]] - mags[order[1]]) if len(mags) > 1 else lam_max
    v_dom = np.real(eigvecs[:, int(order[0])])
    if np.sum(v_dom) < 0:
        v_dom = -v_dom
    norm = np.linalg.norm(v_dom)
    vec = np.abs(v_dom) / norm if norm > 0.0 else np.zeros(mat.shape[0])
    return lam_max, gap, vec


def compute_damped_eigenvector(w_mat, h=0.85, complete_graph=True):
    """Compute damped score-ratio Perron-Frobenius ranking.

    A_ij^(h) = h * (W_ij + 1) / (W_ij + W_ji + 2).
    When complete_graph=True, every off-diagonal pair (i != j) receives
    the damped ratio (so unplayed pairs receive h/2); when False, only
    played pairs (W_ij + W_ji > 0) are nonzero.
    """
    n = w_mat.shape[0]
    a_damp = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            total = w_mat[i, j] + w_mat[j, i]
            if complete_graph or total > 0.0:
                a_damp[i, j] = h * (w_mat[i, j] + 1.0) / (total + 2.0)
    lam_max, gap, vec = _perron_eigenvector(a_damp)
    return a_damp, lam_max, gap, vec


def run_ranking_models(teams, matches):
    """Compute standardized Average Net-Score, 3-Generation, Eigenvector,
    Colley, and Massey rankings.
    """
    n = len(teams)
    team_idx = {team: i for i, team in enumerate(teams)}

    a_sec = np.zeros((n, n), dtype=float)
    w_mat = np.zeros((n, n), dtype=float)
    games = np.zeros((n, n), dtype=float)
    wins = np.zeros(n, dtype=float)
    losses = np.zeros(n, dtype=float)
    pts_for = np.zeros(n, dtype=float)
    pts_against = np.zeros(n, dtype=float)

    for t1, p1, t2, p2 in matches:
        i, j = team_idx[t1], team_idx[t2]
        w_mat[i, j] += p1
        w_mat[j, i] += p2
        games[i, j] += 1.0
        games[j, i] += 1.0
        pts_for[i] += p1
        pts_against[i] += p2
        pts_for[j] += p2
        pts_against[j] += p1

        if p1 > p2:
            a_sec[i, j] += 1.0
            wins[i] += 1.0
            losses[j] += 1.0
        elif p2 > p1:
            a_sec[j, i] += 1.0
            wins[j] += 1.0
            losses[i] += 1.0
        else:  # Draw handling (0.5 win and 0.5 loss each)
            wins[i] += 0.5
            losses[i] += 0.5
            wins[j] += 0.5
            losses[j] += 0.5

    # 1. Average Net-Score Vector: S_i = (1 / n_i) * sum_j s_ij
    games_played = np.sum(games, axis=1)
    raw_diff = pts_for - pts_against
    net_score = np.divide(
        raw_diff,
        games_played,
        out=np.zeros(n, dtype=float),
        where=games_played > 0,
    )

    # 2. 3-Generation Ranking: R_2 = sum_{m=0}^2 (A^*)^m S
    # Note: Using A^* = A_sec + A_sec^T + I counts decisive games + self-loop.
    # For balanced double round-robins with draws (e.g., WC 2022 Group B),
    # this avoids the trivial collapse J_n S = 0 that occurs if A^* is replaced
    # by the binary all-ones matrix (since sum_i S_i = 0).
    a_star = a_sec + a_sec.T + np.eye(n)
    gen3 = sum(
        np.linalg.matrix_power(a_star, m) @ net_score for m in range(3)
    )

    # 3. Undamped Eigenvector Ranking (Score-Ratio, A_ii = 0)
    a_eig = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                denom = w_mat[i, j] + w_mat[j, i]
                if denom > 0.0:
                    a_eig[i, j] = w_mat[i, j] / denom
    if np.any(a_eig):
        eig_lambda, eig_gap, eigenvector = _perron_eigenvector(a_eig)
    else:
        eig_lambda, eig_gap, eigenvector = 0.0, 0.0, np.zeros(n, dtype=float)

    # 4. Colley Method: C r = b, C = 2I + L
    deg = np.diag(games_played)
    laplacian = deg - games
    colley_mat = 2.0 * np.eye(n) + laplacian
    rhs = 1.0 + 0.5 * (wins - losses)
    colley = np.linalg.solve(colley_mat, rhs)

    # 5. Massey Method: M r = p, modified M_tilde with last row 1^T, p_n = 0
    assert np.linalg.matrix_rank(laplacian) == n - 1, (
        "Schedule graph must be connected for Massey uniqueness."
    )
    m_tilde = laplacian.copy()
    m_tilde[-1, :] = 1.0
    p_tilde = raw_diff.copy()
    p_tilde[-1] = 0.0
    det_m_tilde = float(np.linalg.det(m_tilde))
    assert abs(det_m_tilde) > 1e-9, "Modified Massey matrix must be invertible."
    massey = np.linalg.solve(m_tilde, p_tilde)
    assert abs(np.sum(massey)) < 1e-9, "Massey ratings must sum to zero."

    # Sort descending by Colley rating
    order = np.argsort(-colley, kind="stable")
    res = {
        "teams": [teams[i] for i in order],
        "orig_teams": list(teams),
        "order": order,
        "wins": wins[order],
        "losses": losses[order],
        "raw_diff": raw_diff[order],
        "net_score": net_score[order],
        "gen3": gen3[order],
        "eigenvector": eigenvector[order],
        "colley": colley[order],
        "massey": massey[order],
        "w_mat": w_mat,
        "a_eig": a_eig,
        "eig_lambda": eig_lambda,
        "eig_gap": eig_gap,
        "det_m_tilde": det_m_tilde,
    }
    res["ranks"] = {
        k: compute_ranks(res[k])
        for k in ("net_score", "gen3", "eigenvector", "colley", "massey")
    }
    return res


def format_wl(wins, losses):
    """Format win-loss record cleanly (integers if whole, else 1 decimal)."""
    if wins == int(wins) and losses == int(losses):
        return f"{int(wins)}-{int(losses)}"
    return f"{wins:.1f}-{losses:.1f}"


def print_results_table(title, res):
    """Print formatted ranking scores (3 decimals) and ordinal ranks."""
    print(f"\n=== {title} ===")
    print(
        f"Undamped PF lambda_max = {res['eig_lambda']:.3f}, "
        f"spectral gap = {res['eig_gap']:.3f}, "
        f"det(M_tilde) = {res['det_m_tilde']:.3f}"
    )
    header = (
        f"{'Team':<5} {'W-L':>8} {'Avg-S':>13} {'3-Gen(R2)':>14} "
        f"{'Eigenvector':>15} {'Colley':>13} {'Massey':>14}"
    )
    print(header)
    print("-" * len(header))
    for i, team in enumerate(res["teams"]):
        r = res["ranks"]
        wl_s = format_wl(res["wins"][i], res["losses"][i])
        ns_s = f"{res['net_score'][i]:+.3f} (#{r['net_score'][i]})"
        g3_s = f"{res['gen3'][i]:+.3f} (#{r['gen3'][i]})"
        ev_s = f"{res['eigenvector'][i]:.3f} (#{r['eigenvector'][i]})"
        cl_s = f"{res['colley'][i]:.3f} (#{r['colley'][i]})"
        ms_s = f"{res['massey'][i]:+.3f} (#{r['massey'][i]})"
        print(
            f"{team:<5} {wl_s:>8} {ns_s:>13} {g3_s:>14} "
            f"{ev_s:>15} {cl_s:>13} {ms_s:>14}"
        )


def print_damped_pf_comparison(title, res):
    """Print undamped vs. damped (h=0.85, h=1.0) Perron-Frobenius comparison."""
    teams_orig = res["orig_teams"]
    order = res["order"]
    w_mat = res["w_mat"]

    _, lam_c_085, gap_c_085, vec_c_085 = compute_damped_eigenvector(
        w_mat, h=0.85, complete_graph=True
    )
    _, lam_c_100, gap_c_100, vec_c_100 = compute_damped_eigenvector(
        w_mat, h=1.00, complete_graph=True
    )
    _, lam_p_085, gap_p_085, vec_p_085 = compute_damped_eigenvector(
        w_mat, h=0.85, complete_graph=False
    )
    _, lam_p_100, gap_p_100, vec_p_100 = compute_damped_eigenvector(
        w_mat, h=1.00, complete_graph=False
    )

    print(f"\n=== DAMPED PERRON-FROBENIUS CHECK: {title} ===")
    print(
        f"Undamped           : lambda_max = {res['eig_lambda']:.3f}, "
        f"gap = {res['eig_gap']:.3f}"
    )
    print(
        f"Damped Played h=0.85: lambda_max = {lam_p_085:.3f}, "
        f"gap = {gap_p_085:.3f} (h=1.00: lambda_max = {lam_p_100:.3f}, "
        f"gap = {gap_p_100:.3f})"
    )
    print(
        f"Damped Complete 0.85: lambda_max = {lam_c_085:.3f}, "
        f"gap = {gap_c_085:.3f} (h=1.00: lambda_max = {lam_c_100:.3f}, "
        f"gap = {gap_c_100:.3f})"
    )

    rk_undamped = compute_ranks(res["eigenvector"])
    rk_p085 = compute_ranks(vec_p_085[order])
    rk_c085 = compute_ranks(vec_c_085[order])
    print(
        f"{'Team':<5} {'Undamped':>14} {'Played h=0.85':>16} "
        f"{'Complete h=0.85':>17}"
    )
    print("-" * 55)
    for idx_sorted, orig_idx in enumerate(order):
        team = teams_orig[orig_idx]
        u_s = f"{res['eigenvector'][idx_sorted]:.3f} (#{rk_undamped[idx_sorted]})"
        p_s = f"{vec_p_085[orig_idx]:.3f} (#{rk_p085[idx_sorted]})"
        c_s = f"{vec_c_085[orig_idx]:.3f} (#{rk_c085[idx_sorted]})"
        print(f"{team:<5} {u_s:>14} {p_s:>16} {c_s:>17}")


def compute_l1_shifts(orig, mod):
    """Compute total L1 absolute rank shift per method across all teams."""
    mod_pos = {team: idx for idx, team in enumerate(mod["teams"])}
    shifts = {}
    for method in ("net_score", "gen3", "eigenvector", "colley", "massey"):
        shifts[method] = sum(
            abs(
                int(orig["ranks"][method][i])
                - int(mod["ranks"][method][mod_pos[team]])
            )
            for i, team in enumerate(orig["teams"])
        )
    return shifts


def annotate_bars(ax, bars, fmt, fontsize=9.8, fontweight="normal", dx=0):
    """Place numeric labels above each bar in a bar container."""
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(dx, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=fontweight,
        )


def configure_plot_style():
    """Apply consistent serif typography (~10.5pt at 1:1 LaTeX scale)."""
    plt.rcParams.update({
        "font.size": 10.5,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_sec_comparison(res_sec, output_path):
    """Generate Figure 4.1: 2019 SEC-East Colley vs. Eigenvector chart."""
    teams = res_sec["teams"]
    x = np.arange(len(teams))
    width = 0.41

    fig, ax = plt.subplots(figsize=(6.30, 3.15))
    b1 = ax.bar(
        x - width / 2, res_sec["colley"], width,
        label="Colley Rating", color="#1B365D", zorder=3,
    )
    b2 = ax.bar(
        x + width / 2, res_sec["eigenvector"], width,
        label="Eigenvector Score", color="#2A9D8F", zorder=3,
    )
    annotate_bars(ax, b1, "{:.3f}", fontsize=9.6, dx=-1.0)
    annotate_bars(ax, b2, "{:.3f}", fontsize=9.6, dx=1.0)

    ax.set_title(
        "2019 SEC-East: Colley Rating vs. Eigenvector Score",
        fontsize=11.5, fontweight="bold", pad=8,
    )
    ax.set_ylabel("Rating / Score Value", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(teams, fontsize=10.5)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_xlim(-0.55, len(teams) - 0.45)
    ax.set_ylim(0.0, 0.88)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=10.0)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_wc_rank_trajectories(res_wc, fifa_ranks, output_path):
    """Generate Figure 4.2: 2022 AFC Qualifiers rank trajectory chart."""
    methods = [
        "Official\nFIFA", "Colley", "Eigenvector", "Net-Score",
        "3-Generation",
    ]
    x = np.arange(len(methods), dtype=float)
    styles = {
        "KSA": ("#1B365D", "o"), "JPN": ("#2A9D8F", "s"),
        "AUS": ("#E67E22", "^"), "OMA": ("#5C768D", "D"),
        "CHN": ("#7B5EA7", "v"), "VIE": ("#C0392B", "P"),
    }

    r = res_wc["ranks"]
    teams = res_wc["teams"]
    rank_grid = {
        team: [
            fifa_ranks[team], int(r["colley"][i]),
            int(r["eigenvector"][i]), int(r["net_score"][i]),
            int(r["gen3"][i]),
        ]
        for i, team in enumerate(teams)
    }

    # Apply a small symmetric horizontal dodge at exact rank ties
    x_pos = {team: x.copy() for team in teams}
    for col in range(len(methods)):
        groups = {}
        for team in teams:
            groups.setdefault(rank_grid[team][col], []).append(team)
        for tied_teams in groups.values():
            if len(tied_teams) > 1:
                offsets = np.linspace(-0.045, 0.045, len(tied_teams))
                for team, dx in zip(tied_teams, offsets):
                    x_pos[team][col] += dx

    fig, ax = plt.subplots(figsize=(5.55, 3.10))
    for team in teams:
        color, marker = styles[team]
        ax.plot(
            x_pos[team], rank_grid[team], label=team, color=color,
            marker=marker, linewidth=1.9, markersize=7.0,
            markeredgecolor="white", markeredgewidth=0.7, zorder=3,
        )

    ax.set_title(
        "2022 World Cup AFC Qualifiers (Group B): Rank Trajectory",
        fontsize=11.2, fontweight="bold", pad=8,
    )
    ax.set_ylabel("Rank Position (1 = Best)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10.2)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_xlim(-0.26, len(methods) - 0.74)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_yticklabels(["#1", "#2", "#3", "#4", "#5", "#6"])
    ax.set_ylim(6.45, 0.55)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        title="Team", title_fontsize=10.2, fontsize=10.0,
        bbox_to_anchor=(1.02, 0.5), loc="center left",
        frameon=True, facecolor="white",
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_sensitivity_analysis(res_orig, res_mod, l1_shifts, output_path):
    """Generate Figure 4.3: Compact Volatility (L1) & Colley stability (~8.1 cm)."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.30, 3.30), gridspec_kw={"height_ratios": [1.0, 1.22]}
    )

    # Top panel: Method volatility (L1 total absolute rank shift)
    labels = ["Colley", "Eigenvector", "Net-Score", "3-Generation"]
    keys = ["colley", "eigenvector", "net_score", "gen3"]
    vals = [l1_shifts[k] for k in keys]
    colors = ["#2A9D8F", "#1B365D", "#5C768D", "#A93226"]
    x1 = np.arange(len(labels))

    b_top = ax1.bar(x1, vals, width=0.45, color=colors, zorder=3)
    annotate_bars(ax1, b_top, "{:.0f}", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "Method Volatility (Lower = More Robust)",
        fontsize=10.8, fontweight="bold", pad=5,
    )
    ax1.set_ylabel("L1 Rank Shift", fontsize=10.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels, fontsize=9.8)
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.set_ylim(0, 23)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax1.set_axisbelow(True)

    # Bottom panel: Colley rating stability before vs. after perturbation
    teams = res_orig["teams"]
    mod_map = {t: res_mod["colley"][j] for j, t in enumerate(res_mod["teams"])}
    mod_vals = np.array([mod_map[t] for t in teams])
    x2 = np.arange(len(teams))
    width = 0.40

    b_orig = ax2.bar(
        x2 - width / 2, res_orig["colley"], width,
        label="Original (GA 30-6 VAN)", color="#1B365D", zorder=3,
    )
    b_mod = ax2.bar(
        x2 + width / 2, mod_vals, width,
        label="Modified (VAN 30-6 GA)", color="#E67E22", zorder=3,
    )
    annotate_bars(ax2, b_orig, "{:.3f}", fontsize=8.8, dx=-1.2)
    annotate_bars(ax2, b_mod, "{:.3f}", fontsize=8.8, dx=1.2)

    ax2.set_title(
        "Colley Rating Stability (Before vs. After Perturbation)",
        fontsize=10.8, fontweight="bold", pad=5,
    )
    ax2.set_ylabel("Colley Rating", fontsize=10.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(teams, fontsize=9.8)
    ax2.tick_params(axis="y", labelsize=9.5)
    ax2.set_xlim(-0.55, len(teams) - 0.45)
    ax2.set_ylim(0.0, 1.30)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white",
        framealpha=0.92, fontsize=8.8,
    )

    fig.tight_layout(h_pad=0.85)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main():
    """Run all three case-study investigations and export vector figures."""
    base_dir = Path(__file__).resolve().parent
    fig_dir = (
        base_dir.parent / "figures"
        if base_dir.name == "python"
        else base_dir / "figures"
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    # --- 1. 2019 SEC-East Case Study ---
    teams_sec = ["FL", "GA", "KY", "MIZ", "SC", "TN", "VAN"]
    matches_sec = [
        ("FL", 29, "KY", 21), ("FL", 34, "TN", 3), ("FL", 38, "SC", 27),
        ("TN", 14, "GA", 43), ("TN", 41, "SC", 21), ("KY", 7, "SC", 24),
        ("KY", 0, "GA", 21), ("KY", 29, "MIZ", 7), ("GA", 30, "VAN", 6),
        ("GA", 17, "SC", 21), ("MIZ", 34, "SC", 14), ("MIZ", 14, "VAN", 21),
    ]
    res_sec = run_ranking_models(teams_sec, matches_sec)
    print_results_table("SEC-EAST 2019 (STANDARDIZED)", res_sec)
    print_damped_pf_comparison("SEC-EAST 2019", res_sec)
    plot_sec_comparison(res_sec, fig_dir / "fig_4.1.pdf")

    # --- 2. 2022 World Cup AFC Third Round Qualifiers (Group B) ---
    teams_wc = ["KSA", "JPN", "AUS", "OMA", "CHN", "VIE"]
    matches_wc = [
        ("JPN", 0, "OMA", 1), ("AUS", 3, "CHN", 0), ("KSA", 3, "VIE", 1),
        ("VIE", 0, "AUS", 1), ("CHN", 0, "JPN", 1), ("OMA", 0, "KSA", 1),
        ("KSA", 1, "JPN", 0), ("AUS", 3, "OMA", 1), ("CHN", 3, "VIE", 2),
        ("JPN", 2, "AUS", 1), ("OMA", 3, "VIE", 1), ("KSA", 3, "CHN", 2),
        ("AUS", 0, "KSA", 0), ("VIE", 0, "JPN", 1), ("CHN", 1, "OMA", 1),
        ("VIE", 0, "KSA", 1), ("CHN", 1, "AUS", 1), ("OMA", 0, "JPN", 1),
        ("AUS", 4, "VIE", 0), ("JPN", 2, "CHN", 0), ("KSA", 1, "OMA", 0),
        ("JPN", 2, "KSA", 0), ("VIE", 3, "CHN", 1), ("OMA", 2, "AUS", 2),
        ("AUS", 0, "JPN", 2), ("VIE", 0, "OMA", 1), ("CHN", 1, "KSA", 1),
        ("JPN", 1, "VIE", 1), ("OMA", 2, "CHN", 0), ("KSA", 1, "AUS", 0),
    ]
    fifa_ranks = {
        "KSA": 1, "JPN": 2, "AUS": 3, "OMA": 4, "CHN": 5, "VIE": 6,
    }
    res_wc = run_ranking_models(teams_wc, matches_wc)
    print_results_table("2022 WORLD CUP AFC QUALIFIERS (GROUP B)", res_wc)
    print_damped_pf_comparison("2022 WC AFC GROUP B", res_wc)
    plot_wc_rank_trajectories(res_wc, fifa_ranks, fig_dir / "fig_4.2.pdf")

    # --- 3. Sensitivity Test (Reversed GA 6 - 30 VAN) ---
    matches_sec_mod = [
        ("GA", 6, "VAN", 30) if m == ("GA", 30, "VAN", 6) else m
        for m in matches_sec
    ]
    res_sec_mod = run_ranking_models(teams_sec, matches_sec_mod)
    print_results_table("SENSITIVITY TEST (MODIFIED GA vs. VAN)", res_sec_mod)

    l1_shifts = compute_l1_shifts(res_sec, res_sec_mod)
    print("\n=== TOTAL L1 RANK SHIFTS ===")
    for name, key in [
        ("Colley", "colley"),
        ("Eigenvector", "eigenvector"),
        ("Net-Score", "net_score"),
        ("Massey", "massey"),
        ("3-Generation", "gen3"),
    ]:
        print(f"{name:<14}: {l1_shifts[key]} positions")
    plot_sensitivity_analysis(
        res_sec, res_sec_mod, l1_shifts, fig_dir / "fig_4.3.pdf"
    )


if __name__ == "__main__":
    main()
