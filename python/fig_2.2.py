"""Generate Figure 2.2: Weighted graph (archaeology dig sites) and its
adjacency matrix (Chapter 2).
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch


def draw_parenthesis(ax, x_edge: float, y_bot: float, y_top: float,
                     side: str = "left", bow: float = 0.14) -> None:
    """Draw a smooth vector parenthesis using a cubic Bezier curve."""
    sign = 1.0 if side == "left" else -1.0
    h = y_top - y_bot
    verts = [
        (x_edge + sign * bow, y_bot),
        (x_edge, y_bot + 0.25 * h),
        (x_edge, y_top - 0.25 * h),
        (x_edge + sign * bow, y_top),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4
    ]
    patch = PathPatch(
        MplPath(verts, codes), facecolor="none", edgecolor="#111827",
        linewidth=1.15, capstyle="round", zorder=3,
    )
    ax.add_patch(patch)


def draw_weighted_dig_graph(output_path: Path) -> None:
    """Draw the weighted archaeology dig-site graph alongside its matrix."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
    })

    # Native size ~5.35 x 1.50 in -> 1:1 when included at width=0.85\linewidth
    pos = {
        "Dig1": np.array([0.32, 0.72]),
        "Dig2": np.array([1.78, 0.72]),
        "Dig3": np.array([3.02, 1.20]),
        "Dig4": np.array([3.02, 0.24]),
    }

    node_labels = {
        "Dig1": ("Dig1", 0.00, 0.11, "center", "bottom"),
        "Dig2": ("Dig2", -0.04, 0.12, "center", "bottom"),
        "Dig3": ("Dig3", 0.04, 0.10, "center", "bottom"),
        "Dig4": ("Dig4", 0.04, -0.11, "center", "top"),
    }

    # (u, v, weight, normal_offset)
    edges = [
        ("Dig1", "Dig2", "5", -0.15),
        ("Dig2", "Dig3", "1",  0.15),
        ("Dig2", "Dig4", "6", -0.15),
        ("Dig3", "Dig4", "3",  0.16),
    ]

    fig, ax = plt.subplots(figsize=(5.35, 1.52))
    ax.set_aspect("equal")
    ax.axis("off")

    # Draw undirected weighted edges
    for u, v, weight, offset in edges:
        p1, p2 = pos[u], pos[v]
        ax.plot(
            [p1[0], p2[0]], [p1[1], p2[1]],
            color="#4B5563", linewidth=1.1, zorder=2,
        )
        vec = p2 - p1
        unit_normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec)
        mid = 0.5 * (p1 + p2) + offset * unit_normal
        ax.text(
            mid[0], mid[1], weight,
            fontsize=11.5, fontweight="bold", color="#111827",
            ha="center", va="center", zorder=4,
        )

    # Draw vertices and labels
    for key, (x, y) in pos.items():
        ax.scatter(
            [x], [y], s=55, facecolor="#1F2937", edgecolor="white",
            linewidth=0.8, zorder=5,
        )
        lbl, dx, dy, ha, va = node_labels[key]
        ax.text(
            x + dx, y + dy, lbl,
            fontsize=11.5, color="#111827", ha=ha, va=va, zorder=6,
        )

    # Draw the 4x4 weighted adjacency matrix cleanly on the right
    matrix = [
        [0, 5, 0, 0],
        [5, 0, 1, 6],
        [0, 1, 0, 3],
        [0, 6, 3, 0],
    ]
    mat_x0, mat_y0 = 4.06, 1.125
    dx_col, dy_row = 0.30, 0.27
    for r, row in enumerate(matrix):
        for c, val in enumerate(row):
            ax.text(
                mat_x0 + c * dx_col,
                mat_y0 - r * dy_row,
                str(val),
                fontsize=11.5, color="#111827",
                ha="center", va="center", zorder=4,
            )

    y_top = mat_y0 + 0.17
    y_bot = mat_y0 - 3 * dy_row - 0.17
    draw_parenthesis(ax, mat_x0 - 0.24, y_bot, y_top, side="left", bow=0.11)
    draw_parenthesis(
        ax, mat_x0 + 3 * dx_col + 0.24, y_bot, y_top, side="right", bow=0.11
    )

    ax.set_xlim(0.04, 5.32)
    ax.set_ylim(-0.02, 1.48)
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
    draw_weighted_dig_graph(fig_dir / "fig_2.2.pdf")


if __name__ == "__main__":
    main()
