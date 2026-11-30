"""Generate Figure 3.1: Weighted directed dominance graph for six marmots
(Exercise 9, Chapter 3).
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def draw_marmot_graph(output_path: Path) -> None:
    """Draw the six-marmot dominance digraph and export as a vector PDF."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.2,
    })

    # Compact vertex coordinates (~5.6 x 2.55 in -> ~7.0 cm tall at 0.9\linewidth)
    pos = {
        "v11": np.array([0.55, 2.35]),
        "v13": np.array([3.00, 1.80]),
        "v10": np.array([5.40, 1.80]),
        "v15": np.array([0.95, 0.82]),
        "v14": np.array([3.70, 0.74]),
        "v12": np.array([2.35, 0.14]),
    }

    # (display_label, dx, dy, ha, va)
    node_labels = {
        "v11": (r"$v_{11}$", 0.00, 0.12, "center", "bottom"),
        "v13": (r"$v_{13}$", 0.00, 0.12, "center", "bottom"),
        "v10": (r"$v_{10}$", 0.00, 0.12, "center", "bottom"),
        "v15": (r"$v_{15}$", -0.10, -0.09, "right", "top"),
        "v14": (r"$v_{14}$", 0.12, -0.06, "left", "top"),
        "v12": (r"$v_{12}$", 0.15, -0.02, "left", "center"),
    }

    # (source, target, weight, t_along_edge, normal_offset_in_data_units)
    # Normal vector points 90 deg counterclockwise from (source -> target).
    edges = [
        ("v13", "v11", "11", 0.54, 0.18),
        ("v15", "v11", "10", 0.50, -0.19),
        ("v13", "v10", "6",  0.50, -0.17),
        ("v10", "v14", "3",  0.48, -0.18),
        ("v14", "v13", "10", 0.50, -0.19),
        ("v12", "v13", "15", 0.65, 0.19),
        ("v14", "v15", "14", 0.57, 0.17),
        ("v12", "v15", "15", 0.50, 0.19),
        ("v12", "v14", "12", 0.50, -0.19),
    ]

    fig, ax = plt.subplots(figsize=(5.6, 2.55))
    ax.set_aspect("equal")
    ax.axis("off")

    # Draw directed edges
    for u, v, weight, t, offset in edges:
        p1, p2 = pos[u], pos[v]
        arrow = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=7.5,head_width=3.4",
            color="#1F2937",
            linewidth=1.1,
            shrinkA=6.2,
            shrinkB=6.2,
            zorder=2,
        )
        ax.add_patch(arrow)

        # Position weight label cleanly offset from the edge
        vec = p2 - p1
        unit_normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec)
        lbl_pos = p1 + t * vec + offset * unit_normal
        ax.text(
            lbl_pos[0], lbl_pos[1], weight,
            fontsize=11.0, fontweight="bold", color="#111827",
            ha="center", va="center", zorder=4,
        )

    # Draw vertices and mathematical labels
    for key, (x, y) in pos.items():
        ax.scatter(
            [x], [y], s=54, facecolor="#111827", edgecolor="white",
            linewidth=0.8, zorder=5,
        )
        lbl, dx, dy, ha, va = node_labels[key]
        ax.text(
            x + dx, y + dy, lbl,
            fontsize=12.5, color="#111827", ha=ha, va=va, zorder=6,
        )

    ax.set_xlim(0.15, 5.75)
    ax.set_ylim(-0.10, 2.70)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    fig_dir = (
        base_dir.parent / "figures"
        if base_dir.name == "python"
        else base_dir / "figures"
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw_marmot_graph(fig_dir / "fig_3.1.pdf")


if __name__ == "__main__":
    main()
