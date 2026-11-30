"""Generate Figure 2.1: Original 4-vertex directed unweighted graph (Chapter 2)."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def draw_directed_graph(output_path: Path) -> None:
    """Draw the 4-vertex directed graph and save as a vector PDF."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
    })

    # Native size 5.0 x 1.90 in -> ~1:1 when included at width=0.8\linewidth
    pos = {
        "v1": np.array([0.65, 0.95]),
        "v2": np.array([2.45, 1.62]),
        "v3": np.array([4.35, 0.95]),
        "v4": np.array([2.45, 0.28]),
    }

    node_labels = {
        "v1": (r"$v_1$", -0.14, 0.00, "right", "center"),
        "v2": (r"$v_2$", 0.00, 0.13, "center", "bottom"),
        "v3": (r"$v_3$", 0.14, 0.00, "left", "center"),
        "v4": (r"$v_4$", 0.00, -0.14, "center", "top"),
    }

    # 6 directed edges matching A_{2.1,dir} in ch2_examples.py:
    # in_deg = [1, 1, 2, 2], out_deg = [2, 2, 1, 1]
    edges = [
        ("v1", "v2", 0.0),
        ("v1", "v3", 0.14),
        ("v2", "v3", 0.0),
        ("v2", "v4", 0.14),
        ("v3", "v4", 0.0),
        ("v4", "v1", 0.0),
    ]

    fig, ax = plt.subplots(figsize=(5.0, 1.90))
    ax.set_aspect("equal")
    ax.axis("off")

    for u, v, rad in edges:
        conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
        arrow = FancyArrowPatch(
            pos[u], pos[v],
            connectionstyle=conn,
            arrowstyle="-|>,head_length=8,head_width=3.6",
            color="#374151",
            linewidth=1.1,
            shrinkA=6.5,
            shrinkB=6.5,
            zorder=2,
        )
        ax.add_patch(arrow)

    for key, (x, y) in pos.items():
        ax.scatter(
            [x], [y], s=58, facecolor="#1F2937", edgecolor="white",
            linewidth=0.8, zorder=5,
        )
        lbl, dx, dy, ha, va = node_labels[key]
        ax.text(
            x + dx, y + dy, lbl,
            fontsize=13.0, color="#111827", ha=ha, va=va, zorder=6,
        )

    ax.set_xlim(0.15, 4.85)
    ax.set_ylim(-0.02, 1.92)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    fig_dir = (
        base_dir.parent / "figures"
        if base_dir.name == "python"
        else base_dir / "figures"
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw_directed_graph(fig_dir / "fig_2.1.pdf")


if __name__ == "__main__":
    main()
