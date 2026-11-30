"""Generate Figure 2.3: Directed win-loss graph for the 2019 SEC-East
football example (Chapter 2).
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def draw_sec_digraph(output_path: Path) -> None:
    """Draw the 2019 SEC-East directed graph and save as a vector PDF."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.5,
    })

    # Native size ~5.54 x 1.88 in -> 1:1 when included at width=0.88\linewidth
    pos = {
        "Vanderbilt":     np.array([0.55, 1.32]),
        "Georgia":        np.array([2.25, 1.53]),
        "Tennessee":      np.array([4.15, 1.74]),
        "Missouri":       np.array([1.45, 0.34]),
        "South Carolina": np.array([3.12, 0.94]),
        "Kentucky":       np.array([2.88, 0.16]),
        "Florida":        np.array([4.78, 0.60]),
    }

    # Place every team label clear of all incident edges and minimize vertical span
    node_labels = {
        "Vanderbilt":     ("Vanderbilt",      0.00,  0.11, "center", "bottom"),
        "Georgia":        ("Georgia",         0.00,  0.11, "center", "bottom"),
        "Tennessee":      ("Tennessee",       0.14,  0.00, "left",   "center"),
        "Missouri":       ("Missouri",       -0.14, -0.02, "right",  "center"),
        "South Carolina": ("South\nCarolina", 0.44, -0.02, "left",   "bottom"),
        "Kentucky":       ("Kentucky",        0.16, -0.05, "left",   "top"),
        "Florida":        ("Florida",         0.14,  0.00, "left",   "center"),
    }

    # 12 directed edges (winner -> loser) matching A_SEC
    edges = [
        ("Georgia",        "Vanderbilt"),
        ("Georgia",        "Tennessee"),
        ("Georgia",        "Kentucky"),
        ("Vanderbilt",     "Missouri"),
        ("Tennessee",      "South Carolina"),
        ("Florida",        "Tennessee"),
        ("Florida",        "South Carolina"),
        ("Florida",        "Kentucky"),
        ("South Carolina", "Georgia"),
        ("South Carolina", "Kentucky"),
        ("Missouri",       "South Carolina"),
        ("Kentucky",       "Missouri"),
    ]

    fig, ax = plt.subplots(figsize=(5.54, 1.90))
    ax.set_aspect("equal")
    ax.axis("off")

    for u, v in edges:
        arrow = FancyArrowPatch(
            pos[u], pos[v],
            arrowstyle="-|>,head_length=8,head_width=3.6",
            color="#374151",
            linewidth=1.05,
            shrinkA=6.5,
            shrinkB=6.5,
            zorder=2,
        )
        ax.add_patch(arrow)

    for key, (x, y) in pos.items():
        ax.scatter(
            [x], [y], s=56, facecolor="#1F2937", edgecolor="white",
            linewidth=0.8, zorder=5,
        )
        lbl, dx, dy, ha, va = node_labels[key]
        ax.text(
            x + dx, y + dy, lbl,
            fontsize=11.2, color="#111827", ha=ha, va=va,
            linespacing=1.02, zorder=6,
        )

    ax.set_xlim(0.05, 5.52)
    ax.set_ylim(-0.08, 1.82)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    fig_dir = (
        base_dir.parent / "figures"
        if base_dir.name == "python"
        else base_dir / "figures"
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw_sec_digraph(fig_dir / "fig_2.3.pdf")


if __name__ == "__main__":
    main()
