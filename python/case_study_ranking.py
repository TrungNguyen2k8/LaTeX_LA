"""Computational reproduction, extension, and sensitivity analysis for
matrix-based sports ranking methods (Chapter 4).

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


def run_ranking_models(teams, matches):
    """Compute Net-Score, 3-Generation, Eigenvector, and Colley rankings."""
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

    # 1. Net-Score Vector (S)
    net_score = pts_for - pts_against

    # 2. 3-Generation Ranking
    a_star = a_sec + a_sec.T + np.eye(n)
    gen3 = sum(
        np.linalg.matrix_power(a_star, k) @ net_score for k in range(4)
    )

    # 3. Eigenvector Ranking (Score-Ratio, A_ii = 0)
    a_eig = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                denom = w_mat[i, j] + w_mat[j, i]
                if denom > 0.0:
                    a_eig[i, j] = w_mat[i, j] / denom
    if np.any(a_eig):
        eigvals, eigvecs = np.linalg.eig(a_eig)
        v_dom = np.real(eigvecs[:, int(np.argmax(np.real(eigvals)))])
        norm = np.linalg.norm(v_dom)
        eigenvector = np.abs(v_dom) / norm if norm > 0.0 else np.zeros(n)
    else:
        eigenvector = np.zeros(n, dtype=float)

    # 4. Colley Method
    deg = np.diag(np.sum(games, axis=1))
    colley_mat = 2.0 * np.eye(n) + (deg - games)
    rhs = 1.0 + 0.5 * (wins - losses)
    colley = np.linalg.solve(colley_mat, rhs)

    # Sort descending by Colley rating
    order = np.argsort(-colley, kind="stable")
    res = {
        "teams": [teams[i] for i in order],
        "wins": wins[order],
        "losses": losses[order],
        "net_score": net_score[order],
        "gen3": gen3[order],
        "eigenvector": eigenvector[order],
        "colley": colley[order],
    }
    res["ranks"] = {
        k: compute_ranks(res[k])
        for k in ("net_score", "gen3", "eigenvector", "colley")
    }
    return res


def format_wl(wins, losses):
    """Format win-loss record cleanly (integers if whole, else 1 decimal)."""
    if wins == int(wins) and losses == int(losses):
        return f"{int(wins)}-{int(losses)}"
    return f"{wins:.1f}-{losses:.1f}"


def print_results_table(title, res):
    """Print formatted ranking scores and ordinal ranks as a clean table."""
    print(f"\n=== {title} ===")
    header = (
        f"{'Team':<5} {'W-L':>8} {'Net-Score':>12} {'3-Gen':>13} "
        f"{'Eigenvector':>15} {'Colley':>13}"
    )
    print(header)
    print("-" * len(header))
    for i, team in enumerate(res["teams"]):
        r = res["ranks"]
        wl_s = format_wl(res["wins"][i], res["losses"][i])
        ns_s = f"{res['net_score'][i]:+.0f} (#{r['net_score'][i]})"
        g3_s = f"{res['gen3'][i]:+.0f} (#{r['gen3'][i]})"
        ev_s = f"{res['eigenvector'][i]:.3f} (#{r['eigenvector'][i]})"
        cl_s = f"{res['colley'][i]:.3f} (#{r['colley'][i]})"
        print(
            f"{team:<5} {wl_s:>8} {ns_s:>12} {g3_s:>13} "
            f"{ev_s:>15} {cl_s:>13}"
        )


def compute_l1_shifts(orig, mod):
    """Compute total L1 absolute rank shift per method across all teams."""
    mod_pos = {team: idx for idx, team in enumerate(mod["teams"])}
    shifts = {}
    for method in ("net_score", "gen3", "eigenvector", "colley"):
        shifts[method] = sum(
            abs(int(orig["ranks"][method][i])
                - int(mod["ranks"][method][mod_pos[team]]))
            for i, team in enumerate(orig["teams"])
        )
    return shifts


def annotate_bars(ax, bars, fmt, fontsize=11.0, fontweight="normal", dx=0):
    """Place numeric labels above each bar in a bar container."""
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(dx, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=fontweight,
        )


def configure_plot_style():
    """Apply consistent serif typography (>=11pt at 1:1 LaTeX scale)."""
    plt.rcParams.update({
        "font.size": 11.2,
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
    width = 0.42

    fig, ax = plt.subplots(figsize=(6.42, 2.50))
    b1 = ax.bar(x - width / 2, res_sec["colley"], width,
                label="Colley Rating", color="#1B365D", zorder=3)
    b2 = ax.bar(x + width / 2, res_sec["eigenvector"], width,
                label="Eigenvector Score", color="#2A9D8F", zorder=3)
    annotate_bars(ax, b1, "{:.3f}", fontsize=10.6)
    annotate_bars(ax, b2, "{:.3f}", fontsize=10.6)

    ax.set_title("2019 SEC-East: Colley Rating vs. Eigenvector Score",
                 fontsize=12.0, fontweight="bold", pad=6)
    ax.set_ylabel("Rating / Score Value", fontsize=11.0)
    ax.set_xticks(x)
    ax.set_xticklabels(teams, fontsize=11.0)
    ax.tick_params(axis="y", labelsize=11.0)
    ax.set_xlim(-0.55, len(teams) - 0.45)
    ax.set_ylim(0.0, 0.90)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=10.6)

    fig.tight_layout(pad=0.3)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_wc_rank_trajectories(res_wc, fifa_ranks, output_path):
    """Generate Figure 4.2: 2022 AFC Qualifiers rank trajectory chart."""
    methods = [
        "Official FIFA", "Colley", "Eigenvector", "Net-Score",
        "3-Generation"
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

    fig, ax = plt.subplots(figsize=(6.42, 2.45))
    for team in teams:
        color, marker = styles[team]
        ax.plot(x_pos[team], rank_grid[team], label=team, color=color,
                marker=marker, linewidth=1.9, markersize=7.0,
                markeredgecolor="white", markeredgewidth=0.7, zorder=3)

    ax.set_title("2022 World Cup AFC Qualifiers (Group B): Rank Trajectory",
                 fontsize=12.0, fontweight="bold", pad=6)
    ax.set_ylabel("Rank Position (1 = Best)", fontsize=11.0)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10.8)
    ax.tick_params(axis="y", labelsize=11.0)
    ax.set_xlim(-0.26, len(methods) - 0.74)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_yticklabels(["#1", "#2", "#3", "#4", "#5", "#6"])
    ax.set_ylim(6.50, 0.50)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(title="Team", title_fontsize=10.8, fontsize=10.4,
              bbox_to_anchor=(1.02, 0.5), loc="center left",
              frameon=True, facecolor="white", labelspacing=0.32,
              borderpad=0.38)

    fig.tight_layout(pad=0.3)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_sensitivity_analysis(res_orig, res_mod, l1_shifts, output_path):
    """Generate Figure 4.3: Volatility (L1) and Colley stability panels."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.42, 3.85), gridspec_kw={"height_ratios": [0.76, 1.05]}
    )

    # Top panel: Method volatility (L1 total absolute rank shift)
    labels = ["Colley", "Net-Score", "Eigenvector", "3-Generation"]
    keys = ["colley", "net_score", "eigenvector", "gen3"]
    vals = [l1_shifts[k] for k in keys]
    colors = ["#2A9D8F", "#5C768D", "#1B365D", "#A93226"]
    x1 = np.arange(len(labels))

    b_top = ax1.bar(x1, vals, width=0.46, color=colors, zorder=3)
    annotate_bars(ax1, b_top, "{:.0f}", fontsize=11.0, fontweight="bold")
    ax1.set_title("Method Volatility (Lower = More Robust)",
                  fontsize=11.8, fontweight="bold", pad=5)
    ax1.set_ylabel("Total Abs. Shift (L1)", fontsize=10.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels, fontsize=11.0)
    ax1.tick_params(axis="y", labelsize=10.8)
    ax1.set_ylim(0, 25.5)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax1.set_axisbelow(True)

    # Bottom panel: Colley rating stability before vs. after perturbation
    teams = res_orig["teams"]
    mod_map = {t: res_mod["colley"][j] for j, t in enumerate(res_mod["teams"])}
    mod_vals = np.array([mod_map[t] for t in teams])
    x2 = np.arange(len(teams))
    width = 0.42

    b_orig = ax2.bar(x2 - width / 2, res_orig["colley"], width,
                     label="Original (GA 30-6 VAN)", color="#1B365D",
                     zorder=3)
    b_mod = ax2.bar(x2 + width / 2, mod_vals, width,
                    label="Modified (VAN 30-6 GA)", color="#E67E22",
                    zorder=3)
    annotate_bars(ax2, b_orig, "{:.3f}", fontsize=10.4, dx=-1.2)
    annotate_bars(ax2, b_mod, "{:.3f}", fontsize=10.4, dx=1.2)

    ax2.set_title("Colley Rating Stability (Before vs. After Perturbation)",
                  fontsize=11.8, fontweight="bold", pad=5)
    ax2.set_ylabel("Colley Rating", fontsize=10.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(teams, fontsize=11.0)
    ax2.tick_params(axis="y", labelsize=10.8)
    ax2.set_xlim(-0.55, len(teams) - 0.45)
    ax2.set_ylim(0.0, 0.96)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=10.4,
               loc="upper right")

    fig.tight_layout(pad=0.3, h_pad=0.8)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.03)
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
    print_results_table("SEC-EAST 2019", res_sec)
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
        "KSA": 1, "JPN": 2, "AUS": 3, "OMA": 4, "CHN": 5, "VIE": 6
    }
    res_wc = run_ranking_models(teams_wc, matches_wc)
    print_results_table("2022 WORLD CUP AFC QUALIFIERS (GROUP B)", res_wc)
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
        ("Colley", "colley"), ("Net-Score", "net_score"),
        ("Eigenvector", "eigenvector"), ("3-Generation", "gen3"),
    ]:
        print(f"{name:<14}: {l1_shifts[key]} positions")
    plot_sensitivity_analysis(
        res_sec, res_sec_mod, l1_shifts, fig_dir / "fig_4.3.pdf"
    )


if __name__ == "__main__":
    main()
