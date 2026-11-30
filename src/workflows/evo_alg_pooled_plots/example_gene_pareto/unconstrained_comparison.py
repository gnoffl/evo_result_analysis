"""Pareto-front-over-generations series for the unconstrained run of the example gene.

Two cumulative frame series, sharing one axis range so they are comparable:

- ``plots/unconstrained/``: the unconstrained run's fronts, step by step.
- ``plots/natural_vs_unconstrained/``: the natural (VCF-constrained) run's
  fronts, step by step, plus one extra frame adding the unconstrained final
  front as a reference.

The natural fronts are taken unchanged from ``example_gene_pareto.RUN_DIR``
(every front file in that folder); the unconstrained fronts are chosen via
``UNCONSTRAINED_GENERATIONS``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from workflows.evo_alg_pooled_plots.example_gene_pareto import example_gene_pareto as natural

# --- Hardcoded configuration (one-off script) --------------------------------

UNCONSTRAINED_RUN_DIR = Path(
    "/home/gernot/ARCitect/ARCs/dream/assays/Evolution_runs/dataset/GOF_LOF/GOF/"
    "GOF_single_mutation_251009_121226_109368/"
    "3_AT3G60640_gene:22415750-22417548_251010_084808_760107/saved_populations"
)

# Intermediate generations of the unconstrained run to show; edit to try other
# candidates. The final front (``pareto_front.json``) is always appended.
UNCONSTRAINED_GENERATIONS = [1, 20, 100, 200]

REFERENCE_COLOR = "tab:blue"
REFERENCE_LABEL = "Unconstrained final"

OUTPUT_ROOT = Path(__file__).parent / "plots"


# --- Calculation -------------------------------------------------------------


def front_file_names(generations: list[int]) -> list[str]:
    """Build front file names for the given generations, plus the final front."""
    return [f"pareto_front_gen_{generation:05d}.json" for generation in generations] + [
        "pareto_front.json"
    ]


def load_colored_fronts(
    run_dir: Path, file_names: list[str]
) -> list[tuple[str, list[float], list[float], tuple]]:
    """Load fronts in progression order as ``(label, counts, predictions, color)``."""
    ordered_fronts = natural.order_front_files(file_names)
    colors = natural.sample_gradient_colors(len(ordered_fronts))
    colored_fronts = []
    for (file_name, label), color in zip(ordered_fronts, colors):
        mutation_counts, predictions = natural.load_mutation_prediction(run_dir / file_name)
        colored_fronts.append((label, mutation_counts, predictions, color))
    return colored_fronts


# --- Plotting ----------------------------------------------------------------


def add_reference_front(
    fig: Figure, mutation_counts: list[float], predictions: list[float]
) -> None:
    """Draw the reference front as hollow markers and add it to the legend."""
    ax = fig.axes[0]
    ax.scatter(
        mutation_counts,
        predictions,
        facecolors="none",
        edgecolors=REFERENCE_COLOR,
        zorder=1,
    )
    legend = ax.get_legend()
    handles = list(legend.legend_handles) + [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=REFERENCE_COLOR,
            label=REFERENCE_LABEL,
        )
    ]
    ax.legend(handles=handles, title=legend.get_title().get_text(), loc="lower right")


def save_series(
    colored_fronts: list[tuple[str, list[float], list[float], tuple]],
    start: tuple[list[float], list[float]],
    limits: tuple[tuple[float, float], tuple[float, float]],
    output_dir: Path,
    reference: tuple[list[float], list[float]] | None = None,
) -> None:
    """Save the cumulative frames (start only, then one more front per frame).

    ``reference``, if given, gets one extra frame after the final front: the
    final frame repeated with the reference added.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_front_styles = [(label, color) for label, _, _, color in colored_fronts]
    front_count = len(colored_fronts)
    frame_count = front_count + 1 if reference is None else front_count + 2
    for frame_index in range(frame_count):
        shown_fronts = min(frame_index, front_count)
        fig = natural.plot_fronts_up_to(
            colored_fronts[:shown_fronts],
            *start,
            all_front_styles,
            *limits,
            dim_non_final=(shown_fronts == front_count),
        )
        if reference is not None and frame_index > front_count:
            add_reference_front(fig, *reference)
            label = "unconstrained_reference"
        elif frame_index == 0:
            label = "start"
        else:
            label = colored_fronts[frame_index - 1][0]
        slug = natural._frame_slug(frame_index, label)  # pylint: disable=protected-access
        fig.savefig(
            str(output_dir / f"{slug}.{natural.OUTPUT_FORMAT}"),
            bbox_inches="tight",
            dpi=150,
        )
        plt.close(fig)


def main() -> None:
    """Save the unconstrained series and the natural-with-reference series."""
    sns.set_theme(style="whitegrid")

    natural_fronts = load_colored_fronts(
        natural.RUN_DIR,
        [path.name for path in natural.RUN_DIR.glob(natural.FRONT_GLOB)],
    )
    unconstrained_fronts = load_colored_fronts(
        UNCONSTRAINED_RUN_DIR, front_file_names(UNCONSTRAINED_GENERATIONS)
    )

    all_fronts = natural_fronts + unconstrained_fronts
    limits = natural.compute_shared_limits(
        [count for _, counts, _, _ in all_fronts for count in counts],
        [prediction for _, _, predictions, _ in all_fronts for prediction in predictions],
    )
    _, first_counts, first_predictions, _ = natural_fronts[0]
    start = natural.extract_zero_mutation_points(first_counts, first_predictions)

    save_series(unconstrained_fronts, start, limits, OUTPUT_ROOT / "unconstrained")
    _, final_counts, final_predictions, _ = unconstrained_fronts[-1]
    save_series(
        natural_fronts,
        start,
        limits,
        OUTPUT_ROOT / "natural_vs_unconstrained",
        reference=(final_counts, final_predictions),
    )


if __name__ == "__main__":
    main()
