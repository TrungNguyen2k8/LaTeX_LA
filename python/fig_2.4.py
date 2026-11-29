"""Generate Figure 2.4: Geometric action of matrix A on eigenvectors and a
non-eigenvector (Chapter 2).
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def draw_vector_action(output_path: Path) -> None:
    """Plot the three vector-scaling diagrams with >=11pt rendered typography."""
    plt.rcParams.update({
        "font.size": 11.2,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.85,
    })

    # (solid vector v, dashed vector Av, start point for dashed segment)
    plots_data = [
        ((1, 1), (5, 5), (1, 1)),
        ((2, 2), (10, 10), (2, 2)),
        ((2, 1), (9, 7), (0, 0)),
    ]

    # Native width ~6.25 in -> 1:1 when included at width=1.0\linewidth (6.30 in)
    fig, axes = plt.subplots(1, 3, figsize=(6.25, 2.25))

    for ax, (v_solid, v_dashed, dashed_start) in zip(axes, plots_data):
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

    fig.tight_layout(w_pad=1.4)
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
    draw_vector_action(fig_dir / "fig_2.4.pdf")


if __name__ == "__main__":
    main()
