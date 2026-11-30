"""Generate Figure 2.4(a)-(c): Geometric action of original matrix B = [[3, 1], [2, 2]]
on eigenvectors and a non-eigenvector (Chapter 2).
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def draw_single_vector_action(
    output_path: Path,
    v_solid: tuple[float, float],
    v_dashed: tuple[float, float],
    dashed_start: tuple[float, float],
) -> None:
    """Plot a single vector-scaling diagram at ~1:1 scale for 0.31\\linewidth."""
    plt.rcParams.update({
        "font.size": 11.2,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.85,
    })

    # Native width ~1.95 in -> ~1:1 when included inside a 0.31\linewidth subfigure
    fig, ax = plt.subplots(figsize=(1.95, 1.95))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal", adjustable="box")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.text(-0.22, -0.22, "0", ha="right", va="top", fontsize=11.2)
    ax.tick_params(which="major", direction="in", length=4, labelsize=11.2)
    ax.tick_params(which="minor", direction="in", length=2)

    ax.annotate(
        "", xy=v_solid, xytext=(0, 0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.22",
            color="black", lw=1.05, shrinkA=0, shrinkB=0,
        ),
    )
    ax.annotate(
        "", xy=v_dashed, xytext=dashed_start,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.22",
            color="black", lw=1.05, linestyle=(0, (4, 3)),
            shrinkA=0, shrinkB=0,
        ),
    )

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def draw_vector_action(fig_dir: Path) -> None:
    """Generate the three separate subfigure PDFs for Figure 2.4."""
    # For B = [[3, 1], [2, 2]]:
    #   B(1, 1)^T = (4, 4)^T = 4(1, 1)^T
    #   B(2, 2)^T = (8, 8)^T = 4(2, 2)^T
    #   B(2, 1)^T = (7, 6)^T (rotated off the line y = x/2)
    plots_data = [
        ("a", (1, 1), (4, 4), (1, 1)),
        ("b", (2, 2), (8, 8), (2, 2)),
        ("c", (2, 1), (7, 6), (0, 0)),
    ]

    for suffix, v_solid, v_dashed, dashed_start in plots_data:
        draw_single_vector_action(
            fig_dir / f"fig_2.4{suffix}.pdf",
            v_solid,
            v_dashed,
            dashed_start,
        )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    fig_dir = (
        base_dir.parent / "figures"
        if base_dir.name == "python"
        else base_dir / "figures"
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw_vector_action(fig_dir)


if __name__ == "__main__":
    main()
