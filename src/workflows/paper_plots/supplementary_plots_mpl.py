"""Render-time matplotlib compositions of supplementary publication figures.

Same construction principle as ``compose_plots_mpl.py``: one function per figure,
hardcoded input paths, a single matplotlib figure built inside the shared
:func:`publication_style` context with the existing plot functions handed an
``ax``. Supplementary figures are typically single-panel, but they use the same
stylesheet so typography matches the main figures exactly.

Run directly::

    conda run -n deepCREshap python src/workflows/paper_plots/supplementary_plots_mpl.py
"""

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import MaxNLocator, NullLocator

from analysis.mutations.analyze_mutations import (
    COLORS,
    calculate_positional_nucleotide_change,
    make_line_plot_rolling_window,
)
from workflows.adversarial.plot import (
    draw_example_panel,
    draw_pooled_panel,
    prepare_predictions,
    select_example_genes,
)
from workflows.adversarial.reevaluate import (
    CSV_FILE_NAME as ADVERSARIAL_CSV_FILE_NAME,
    clean_gene_id,
)
from workflows.analysis_julian.ssr_composition import (
    WINDOW_SIZE,
    base_counts,
    gc,
    jsd_before_after,
    jsd_null,
    load_native_sequences,
    load_sequences,
    one_hot,
    profile_from_counts,
)
from workflows.evo_alg_pooled_plots.benchmarks.runtime_benchmark_calc import (
    RUNTIME_COLUMN,
    SAME_HARDWARE_DEVICE_FOLDERS,
    SAME_HARDWARE_ROOT,
    ScalingFit,
    add_pivot_to_generation_sweep,
    fit_log_log_scaling,
    load_benchmark_runtimes,
)
from workflows.evo_alg_pooled_plots.benchmarks.runtime_benchmark_plot import (
    DEVICE_ORDER,
    REGIME_ORDER,
    SWEPT_PARAMETER_LABELS,
    plot_scaling_fit,
)
from workflows.evo_alg_pooled_plots.tf_comparison.mut5_comparison import (
    LEFT_COLUMNS as MUT5_LEFT_COLUMNS,
    MUTATED_COLUMN as MUT5_MUTATED_COLUMN,
    PAIRED_RUN_A as MUT5_PAIRED_RUN_A,
    PAIRED_RUN_B as MUT5_PAIRED_RUN_B,
    RIGHT_COLUMNS as MUT5_RIGHT_COLUMNS,
    RUNS as MUT5_RUNS,
    SINGLE_RUNS as MUT5_SINGLE_RUNS,
)
from workflows.evo_alg_pooled_plots.tf_comparison.tf_comparison_calc import (
    TF_COLUMN,
    build_matrix,
    order_tfs_by_group_contrast,
    paired_tf_significance,
    single_run_tf_significance,
)
from workflows.evo_alg_pooled_plots.tf_comparison.tf_comparison_plot import (
    plot_heatmap,
    q_to_stars,
)
from workflows.paper_plots.compose_plots_mpl import _populate_fig2
from workflows.paper_plots.style import (
    DOUBLE_COLUMN_MM,
    figure_size_inches,
    panel_label,
    publication_style,
    save_publication_figure,
    sync_axis_limits,
)

OUTPUT_DIR = "src/workflows/paper_plots/figures/supplements"


# ==================================== figure S3 =====================================

# Significance cutoff for keeping a TF family in the figure: a TF is shown when
# its paired ara max-vs-min contrast reaches at least the * tier. Figure 3G uses
# the stricter *** tier; the supplement shows the full significant set.
_SIGNIFICANT_ALPHA = 0.05

# Subtle grey for the group dividers (matches figure 3G).
_SEPARATOR_COLOR = "0.45"
_SEPARATOR_WIDTH = 1.0

# Asterisk glyphs sit high in their text box, so seaborn's va="center" leaves
# them above the cell centre; this nudge (in cell units) re-centres them.
_STAR_VERTICAL_NUDGE = 0.12

# The deepCIS scan suffix carried by every TF-family name from the tnt motif set;
# dropping it keeps the tick labels short without merging distinct families.
_TNT_SUFFIX = "_tnt"


def _short_tf_name(tf_name: str) -> str:
    """Strip the ``_tnt`` motif-set suffix from a TF family name.

    Names from other motif sets (e.g. ``Homeobox_ecoli``) are left untouched, so
    families that differ only by motif set stay distinguishable.

    Args:
        tf_name: TF family name as it appears in the comparison matrix.

    Returns:
        The name without a trailing ``_tnt``, otherwise unchanged.
    """
    if tf_name.endswith(_TNT_SUFFIX):
        return tf_name[: -len(_TNT_SUFFIX)]
    return tf_name


def _mut5_cell_stars(significance: pd.DataFrame) -> Dict[str, Dict[str, str]]:
    """Build the intra-run significance stars for the four 5-mutation runs.

    Mirrors ``mut5_comparison.main``: the ara pair reuses the ``q_a`` / ``q_b``
    columns of the paired analysis, while GOF and LOF are each tested
    independently via :func:`single_run_tf_significance`.

    Args:
        significance: The paired ara max-vs-min significance frame, carrying the
            per-run ``q_a`` / ``q_b`` columns.

    Returns:
        Mapping of run label to ``{tf: stars}`` for the cell annotations.
    """
    _, paired_label_a = MUT5_PAIRED_RUN_A
    _, paired_label_b = MUT5_PAIRED_RUN_B
    cell_stars: Dict[str, Dict[str, str]] = {
        paired_label_a: dict(
            zip(significance[TF_COLUMN], significance["q_a"].map(q_to_stars))
        ),
        paired_label_b: dict(
            zip(significance[TF_COLUMN], significance["q_b"].map(q_to_stars))
        ),
    }
    for run_dir, label in MUT5_SINGLE_RUNS:
        intra = single_run_tf_significance(run_dir, mutated_column=MUT5_MUTATED_COLUMN)
        cell_stars[label] = dict(
            zip(intra[TF_COLUMN], intra["q_intra"].map(q_to_stars))
        )
    return cell_stars


def _significant_mut5_matrix(
    significance: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Build the per-gene diff matrix restricted to the significant TF families.

    The four-run matrix is ordered by group contrast exactly as in
    ``mut5_comparison.main`` (max-favoured families first), then filtered to the
    TFs whose paired ara max-vs-min contrast reaches :data:`_SIGNIFICANT_ALPHA`.

    Args:
        significance: The paired ara max-vs-min significance frame.

    Returns:
        ``(matrix, row_stars)``: the filtered TF x run matrix in display order,
        and the inter-run contrast stars keyed by TF name.
    """
    significant_tfs = set(
        significance.loc[significance["q_contrast"] < _SIGNIFICANT_ALPHA, TF_COLUMN]
    )
    matrix = order_tfs_by_group_contrast(
        build_matrix(
            MUT5_RUNS,
            normalization="per_gene",
            mutated_column=MUT5_MUTATED_COLUMN,
        ),
        MUT5_LEFT_COLUMNS,
        MUT5_RIGHT_COLUMNS,
    )
    matrix = matrix.loc[[tf for tf in matrix.index if tf in significant_tfs]]
    row_stars = dict(
        zip(significance[TF_COLUMN], significance["q_contrast"].map(q_to_stars))
    )
    return matrix, row_stars


def _draw_mut5_tf_heatmap(ax: plt.Axes, colorbar_ax: plt.Axes) -> None:
    """Draw the 5-mutation TF heatmap: significant families across four runs.

    Wide (transposed) layout — TF families along the x axis, the four runs as
    rows — annotated with intra-run significance stars only (no numbers). The
    x tick labels carry the inter-run contrast stars. A subtle grey divider
    separates the maximization rows (ara max, GOF) from the minimization rows
    (ara min, LOF), and a second one splits the max-favoured from the
    min-favoured TF block where the ordering score changes sign.

    Args:
        ax: Axes to draw the heatmap onto.
        colorbar_ax: Thin axes to hold the colour bar.
    """
    paired_dir_a, _ = MUT5_PAIRED_RUN_A
    paired_dir_b, _ = MUT5_PAIRED_RUN_B
    significance = paired_tf_significance(
        paired_dir_a, paired_dir_b, mutated_column=MUT5_MUTATED_COLUMN
    )
    matrix, row_stars = _significant_mut5_matrix(significance)

    plot_heatmap(
        matrix,
        annotate=True,
        cell_stars=_mut5_cell_stars(significance),
        row_stars=row_stars,
        separator_after_column=None,
        annotate_values=False,
        add_colorbar=False,
        transpose=True,
        ax=ax,
    )
    ax.figure.colorbar(
        ax.collections[0], cax=colorbar_ax, label="Δ binding peaks / gene"
    )

    n_tfs = matrix.shape[0]
    # Shorten the TF names but keep the contrast stars produced by plot_heatmap.
    ax.set_xticks(np.arange(n_tfs) + 0.5)
    ax.set_xticklabels(
        [
            f"{_short_tf_name(tf)} {row_stars[tf]}".strip()
            if row_stars.get(tf)
            else _short_tf_name(tf)
            for tf in matrix.index
        ],
        rotation=90,
        ha="center",
    )

    for annotation in ax.texts:
        text_x, text_y = annotation.get_position()
        annotation.set_position((text_x, text_y + _STAR_VERTICAL_NUDGE))

    # Horizontal divider between the maximization and minimization run groups.
    ax.axhline(
        len(MUT5_LEFT_COLUMNS), color=_SEPARATOR_COLOR, linewidth=_SEPARATOR_WIDTH
    )
    # Vertical divider where the ordering score (max-group minus min-group mean)
    # changes sign: max-favoured TFs left, min-favoured right.
    left_mean = matrix[MUT5_LEFT_COLUMNS].mean(axis=1).fillna(0.0)
    right_mean = matrix[MUT5_RIGHT_COLUMNS].mean(axis=1).fillna(0.0)
    n_more_in_max = int(((left_mean - right_mean) > 0).sum())
    if 0 < n_more_in_max < n_tfs:
        ax.axvline(
            n_more_in_max, color=_SEPARATOR_COLOR, linewidth=_SEPARATOR_WIDTH
        )


def _populate_fig_s3(fig: Figure) -> None:
    """Draw supplementary figure S3 (single panel) onto ``fig``.

    Must be called inside a :func:`publication_style` context.

    Args:
        fig: An (empty) figure to populate.
    """
    grid = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[1.0, 0.02], wspace=0.04)
    heatmap_ax = fig.add_subplot(grid[0, 0])
    colorbar_ax = fig.add_subplot(grid[0, 1])
    _draw_mut5_tf_heatmap(heatmap_ax, colorbar_ax)


def fig_s3() -> None:
    """Compose supplementary figure S3: TF binding change at a 5-mutation budget.

    The four-run per-gene TF diff heatmap from the dedicated 5-mutation deepCIS
    rerun, restricted to the TF families whose paired ara max-vs-min contrast is
    significant (q < 0.05). Cells are annotated with intra-run significance stars
    only; the colour encodes the change in binding peaks per gene.
    """
    with publication_style():
        fig = plt.figure(
            figsize=figure_size_inches(DOUBLE_COLUMN_MM, 75.0), layout="constrained"
        )
        _populate_fig_s3(fig)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_publication_figure(
            fig, os.path.join(OUTPUT_DIR, "figS3_tf_comparison_mut5.svg")
        )
        plt.close(fig)


# ==================================== figure S4 =====================================

# Supplementary figure S4: runtime of the evolutionary algorithm on CPU and GPU, from
# the same-hardware benchmark (one uncontended job per device).

# Scaling panels of figure S4: (algorithm, swept config field, panel title), the
# genetic algorithm's two cost drivers, population size and generation count.
_RUNTIME_PANELS: List[Tuple[str, str, str]] = [
    ("ga", "population_size", "Evolutionary algorithm"),
    ("ga", "number_of_generations", "Evolutionary algorithm"),
]

# Mutation-cap control: the lifted-cap cell (cap 2999) and the cell with the same
# population size (100), generation count (1000) and regime but the default cap 90.
# Both ran the same 30 sequences, so they are compared sequence by sequence.
_CAP_CONTROL_LABEL = "maxmut2999"
_CAP_REFERENCE_LABEL = "pop100"
_CAP_CONTROL_REGIME = "unconstrained"
_STRIP_JITTER = 0.15
_STRIP_SEED = 0

# Regime colours taken from the magma colour map, at a dark and a light sample far
# enough apart to stay distinguishable in greyscale as well as in colour.
_REGIME_COLORS: Dict[str, str] = {
    "unconstrained": "#641a80",
    "natural": "#f9795d",
}

# Device styles: (point marker, fit line style). Colour already encodes the regime,
# so the device is told apart by shape; GPU runs sit about two decades below CPU.
_DEVICE_STYLES: Dict[str, Tuple[str, str]] = {
    "CPU": ("o", "-"),
    "GPU": ("^", "--"),
}

# Placement of the R² label at the right end of a fit line: an offset in points per
# regime, unconstrained shifted up and natural down so that labels of nearly
# coinciding lines do not overlap, and the factor the x axis is widened by to make
# room for the labels.
_FIT_LABEL_OFFSET_POINTS: Dict[str, Tuple[float, float]] = {
    "unconstrained": (4.0, 4.0),
    "natural": (4.0, -4.0),
}
_FIT_LABEL_FONTSIZE = 6.0
_X_AXIS_HEADROOM = 1.9

# Panel labels sit far enough left to clear the y axis of a log-log panel.
_PANEL_LABEL_X = -0.22


def _benchmark_runtimes() -> pd.DataFrame:
    """Load the CPU and GPU timings of the same-hardware benchmark tree."""
    return load_benchmark_runtimes(SAME_HARDWARE_ROOT, SAME_HARDWARE_DEVICE_FOLDERS)


def _regime_scaling_fits(panel_runtimes: pd.DataFrame) -> Dict[str, ScalingFit]:
    """Fit a power law to the runtime curve of each mutation regime.

    The fit is of the form ``t = c * x ** k``, with ``t`` the optimization wall time
    in seconds, ``x`` the swept parameter, ``k`` the exponent and ``c`` the
    coefficient; ``k = 1`` is linear scaling. Every regime gets its line, and the R²
    written next to that line says how well the power law describes the curve: below
    the benchmark's R² floor of 0.95 it does not describe it at all, and the exponent
    of such a fit must not be quoted as a scaling law.

    Args:
        panel_runtimes: Rows of one panel — one algorithm, one device, one swept
            parameter, both regimes.

    Returns:
        The fits, keyed by regime.
    """
    fits: Dict[str, ScalingFit] = {}
    present = set(panel_runtimes["regime"].unique())
    for regime in [name for name in REGIME_ORDER if name in present]:
        group = panel_runtimes[panel_runtimes["regime"] == regime]
        fits[regime] = fit_log_log_scaling(
            group["swept_value"], group[RUNTIME_COLUMN]
        )
    return fits


def _label_fit_lines(
    ax: plt.Axes, panel_runtimes: pd.DataFrame, fits: Dict[str, ScalingFit]
) -> None:
    """Write each fit's R² at the right end of its line, in the line's colour.

    Putting the goodness of fit on the line itself rather than into a legend keeps
    it next to the curve it belongs to and leaves the upper part of the panel, where
    the steepest curves run, free.

    Args:
        ax: Axes the fits were drawn onto. Modified in place.
        panel_runtimes: Rows of the panel, used for each regime's x range.
        fits: Fits per regime, as returned by :func:`_regime_scaling_fits`.
    """
    for regime, fit in fits.items():
        group = panel_runtimes[panel_runtimes["regime"] == regime]
        x_end = float(group["swept_value"].max())
        ax.annotate(
            f"R² {fit.r_squared:.2f}",
            xy=(x_end, fit.coefficient * x_end**fit.exponent),
            xytext=_FIT_LABEL_OFFSET_POINTS[regime],
            textcoords="offset points",
            color=_REGIME_COLORS[regime],
            fontsize=_FIT_LABEL_FONTSIZE,
            va="center",
            ha="left",
        )


def _set_sweep_ticks(ax: plt.Axes, swept_values: np.ndarray) -> None:
    """Put one tick per swept level on the logarithmic x axis, labelled as integers.

    Matplotlib's log locator places decade and minor ticks, which on the narrow
    ranges these sweeps cover overlaps its own labels. The swept levels are the
    only x values measured, so they are the only ones worth a tick.

    Args:
        ax: Axes with a logarithmic x axis. Modified in place.
        swept_values: The distinct swept values of the panel.
    """
    levels = np.sort(np.unique(swept_values.astype(float)))
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{int(level)}" for level in levels])
    ax.xaxis.set_minor_locator(NullLocator())


def _draw_runtime_scaling_panel(
    ax: plt.Axes,
    runtimes: pd.DataFrame,
    algorithm: str,
    swept_parameter: str,
    title: str,
) -> None:
    """Draw one runtime-scaling panel of figure S4, CPU and GPU on the same axes.

    Each of the 30 benchmark sequences of every sweep level is a point, coloured by
    mutation regime and shaped by device, on log-log axes; the fitted power law of
    each (device, regime) is drawn as a line whose goodness of fit is written next
    to its right end. The legend is shared by the whole figure, so no panel draws one.

    Args:
        ax: Axes to draw onto.
        runtimes: Runtime frame from :func:`_benchmark_runtimes`.
        algorithm: Algorithm to select, ``"ga"`` or ``"greedy"``.
        swept_parameter: Config field on the x axis.
        title: Panel title.

    Raises:
        ValueError: If the selection is empty, so a silently missing sweep cannot
            be mistaken for an empty panel.
    """
    panel_runtimes = pd.DataFrame(
        runtimes[
            (runtimes["algorithm"] == algorithm)
            & (runtimes["swept_parameter"] == swept_parameter)
        ]
    )
    if panel_runtimes.empty:
        raise ValueError(
            f"No benchmark rows for algorithm {algorithm!r} and swept "
            f"parameter {swept_parameter!r}"
        )
    for device in DEVICE_ORDER:
        device_runtimes = pd.DataFrame(
            panel_runtimes[panel_runtimes["device"] == device]
        )
        if device_runtimes.empty:
            raise ValueError(
                f"No {device} benchmark rows for algorithm {algorithm!r} and swept "
                f"parameter {swept_parameter!r}"
            )
        marker, linestyle = _DEVICE_STYLES[device]
        fits = _regime_scaling_fits(device_runtimes)
        plot_scaling_fit(
            device_runtimes,
            fits=fits,
            x_column="swept_value",
            hue_column="regime",
            palette=_REGIME_COLORS,
            show_legend=False,
            show_title=True,
            title=title,
            xlabel=SWEPT_PARAMETER_LABELS.get(swept_parameter, swept_parameter),
            ax=ax,
            marker=marker,
            linestyle=linestyle,
        )
        _label_fit_lines(ax, device_runtimes, fits)
    _set_sweep_ticks(ax, panel_runtimes["swept_value"].to_numpy())
    # The R² labels sit outside the data range, so the axis is widened to hold them.
    left, right = ax.get_xlim()
    ax.set_xlim(left, right * _X_AXIS_HEADROOM)


def _cap_control_ratios(runtimes: pd.DataFrame) -> pd.DataFrame:
    """Per-sequence runtime ratio of the cap-2999 cell over its cap-90 twin.

    Returns:
        One row per (device, sequence_name) with the column ``ratio``.

    Raises:
        ValueError: If a sequence lacks its partner in the other cell.
    """
    cells = runtimes[
        (runtimes["algorithm"] == "ga")
        & (runtimes["regime"] == _CAP_CONTROL_REGIME)
        & runtimes["label"].isin([_CAP_CONTROL_LABEL, _CAP_REFERENCE_LABEL])
    ]
    wide = cells.pivot(
        index=["device", "sequence_name"], columns="label", values=RUNTIME_COLUMN
    )
    ratios = wide[_CAP_CONTROL_LABEL] / wide[_CAP_REFERENCE_LABEL]
    if ratios.isna().any():
        raise ValueError(
            f"Unpaired sequences between {_CAP_CONTROL_LABEL} and "
            f"{_CAP_REFERENCE_LABEL}: {list(ratios[ratios.isna()].index)}"
        )
    return ratios.rename("ratio").reset_index()


def _draw_cap_control_panel(ax: plt.Axes, ratios: pd.DataFrame) -> None:
    """Strip plot of the cap-control runtime ratios, one jittered column per device.

    Args:
        ax: Axes to draw onto.
        ratios: Frame from :func:`_cap_control_ratios`.

    Raises:
        ValueError: If a device has no ratios.
    """
    generator = np.random.default_rng(_STRIP_SEED)
    for position, device in enumerate(DEVICE_ORDER):
        device_ratios = ratios.loc[ratios["device"] == device, "ratio"]
        if device_ratios.empty:
            raise ValueError(f"No {device} ratios for the mutation-cap control")
        jitter = generator.uniform(-_STRIP_JITTER, _STRIP_JITTER, len(device_ratios))
        ax.scatter(
            position + jitter,
            device_ratios,
            s=8,
            alpha=0.55,
            color=_REGIME_COLORS[_CAP_CONTROL_REGIME],
            marker=MarkerStyle(_DEVICE_STYLES[device][0]),
        )
    ax.axhline(1.0, color="0.45", linestyle=":", linewidth=0.8)
    ax.set_xticks(range(len(DEVICE_ORDER)))
    ax.set_xticklabels(DEVICE_ORDER)
    ax.set_xlim(-0.6, len(DEVICE_ORDER) - 0.4)
    ax.set_ylabel("Runtime ratio (cap 2999 / 90)")
    ax.set_title("Mutation cap control")


def _populate_fig_s4(fig: Figure) -> None:
    """Draw supplementary figure S4 (three panels in one row) onto ``fig``.

    Must be called inside a :func:`publication_style` context.

    Args:
        fig: An (empty) figure to populate.
    """
    runtimes = _benchmark_runtimes()
    grid = fig.add_gridspec(nrows=1, ncols=len(_RUNTIME_PANELS) + 1)
    for index, (algorithm, swept_parameter, title) in enumerate(_RUNTIME_PANELS):
        ax = fig.add_subplot(grid[0, index])
        _draw_runtime_scaling_panel(
            ax, add_pivot_to_generation_sweep(runtimes), algorithm, swept_parameter, title
        )
        if index > 0:
            # The scaling panels share one quantity on the y axis, so labelling the
            # leftmost one is enough and keeps the panels wide.
            ax.set_ylabel("")
        panel_label(ax, "ABC"[index], x=_PANEL_LABEL_X)
    cap_ax = fig.add_subplot(grid[0, len(_RUNTIME_PANELS)])
    _draw_cap_control_panel(cap_ax, _cap_control_ratios(runtimes))
    panel_label(cap_ax, "ABC"[len(_RUNTIME_PANELS)], x=_PANEL_LABEL_X)
    # Regime is encoded by colour and device by marker and line style, so each gets
    # its own entries: coloured squares for the regimes, black shapes for devices.
    regime_handles = [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=_REGIME_COLORS[regime],
            label=regime,
            markersize=4,
        )
        for regime in REGIME_ORDER
    ]
    device_handles = [
        Line2D(
            [],
            [],
            marker=_DEVICE_STYLES[device][0],
            linestyle=_DEVICE_STYLES[device][1],
            color="black",
            label=device,
            markersize=3,
        )
        for device in DEVICE_ORDER
    ]
    fig.legend(
        handles=regime_handles + device_handles,
        loc="outside lower center",
        ncol=len(regime_handles) + len(device_handles),
        frameon=False,
    )


def fig_s4() -> None:
    """Compose supplementary figure S4: CPU and GPU runtime of the evolutionary algorithm.

    Panel A and B give its two cost drivers, the population size and the number of
    generations; panel C shows that lifting the mutation cap leaves the runtime
    essentially unchanged.
    """
    with publication_style():
        fig = plt.figure(
            figsize=figure_size_inches(DOUBLE_COLUMN_MM, 65.0), layout="constrained"
        )
        _populate_fig_s4(fig)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_publication_figure(
            fig, os.path.join(OUTPUT_DIR, "figS4_runtime_scaling.svg")
        )
        plt.close(fig)


# ==================================== figure S6 =====================================

# Supplementary figure S6: the adversarial re-evaluation of both GOF/LOF runs.
# The re-evaluation CSVs written by ``workflows.adversarial.reevaluate``; each
# folder name encodes the evolution run and the model set it was re-scored with.
_ADVERSARIAL_OUTPUT_ROOT = "src/workflows/adversarial/outputs"
_ADVERSARIAL_RUNS: List[Tuple[str, str]] = [
    (
        "GOF_single_mutation_251009_121226_109368__MSR_models_M0X0.75",
        "upregulation targets",
    ),
    (
        "LOF_single_mutation_251020_180028_564570__MSR_models_M0X0.75",
        "downregulation targets",
    ),
]

# The example genes are picked at evenly spaced ranks of the mean normalized gap,
# so with three of them they are the closest, the median and the farthest agreeing
# gene; the ranking itself is described in the caption rather than in the titles.
_NUMBER_OF_EXAMPLE_GENES = 3

# Column titles, written on the top row only: both rows hold the same four panel
# kinds, so the pooled panel and the three gap ranks are named once for both. The
# gene shown in an example panel differs per row and is given in the caption.
_ADVERSARIAL_COLUMN_TITLES: List[str] = [
    "pooled",
    "minimum difference",
    "median difference",
    "maximum difference",
]

# Colours of the two figure elements, taken from the magma samples the other
# supplementary figures use, so the whole supplement reads as one set: the
# optimization model's front in the dark purple, the sibling models in the light
# salmon.
_ADVERSARIAL_REFERENCE_COLOR = "#641a80"
_ADVERSARIAL_OTHERS_COLOR = "#f9795d"

# Panel labels sit left of the y axis; the row identifier sits further out still.
_ADVERSARIAL_PANEL_LABEL_X = -0.30
_ROW_LABEL_X = -0.55


def _load_adversarial_run(run_folder: str) -> pd.DataFrame:
    """Load and prepare one adversarial re-evaluation table.

    Args:
        run_folder: Folder name under :data:`_ADVERSARIAL_OUTPUT_ROOT`.

    Returns:
        The expanded and per gene normalized table, as returned by
        :func:`prepare_predictions`.
    """
    predictions = pd.read_csv(
        os.path.join(_ADVERSARIAL_OUTPUT_ROOT, run_folder, ADVERSARIAL_CSV_FILE_NAME)
    )
    predictions["gene_id"] = predictions["gene_id"].map(clean_gene_id)
    return prepare_predictions(predictions)


def _draw_adversarial_row(
    axes_row: List[plt.Axes],
    prepared: pd.DataFrame,
    is_top_row: bool,
    is_bottom_row: bool,
) -> List[Artist]:
    """Draw one run's four panels: the pooled comparison and three example genes.

    The leftmost panel pools all genes after the per gene normalization; the three
    others show the raw, unnormalized predictions of the closest, the median and
    the farthest agreeing gene, so the pooled band can be read against the
    individual curves it summarizes.

    Args:
        axes_row: The four axes of the row, left to right.
        prepared: Table as returned by :func:`prepare_predictions`.
        is_top_row: Whether this row carries the shared column titles. Both rows
            show the same four panel kinds, so naming them once is enough.
        is_bottom_row: Whether this row carries the shared x axis label.

    Returns:
        The legend handles of the panels, shared by the whole figure.
    """
    legend_handles = draw_pooled_panel(
        axes_row[0],
        prepared,
        show_min_max=False,
        reference_color=_ADVERSARIAL_REFERENCE_COLOR,
        others_color=_ADVERSARIAL_OTHERS_COLOR,
    )
    example_genes = select_example_genes(prepared, _NUMBER_OF_EXAMPLE_GENES)
    for ax, gene_id in zip(axes_row[1:], example_genes):
        # The single-gene panels draw every element, including the min-max band the
        # pooled panel leaves out, so their handles carry the figure's legend.
        legend_handles = draw_example_panel(
            ax,
            prepared,
            gene_id,
            reference_color=_ADVERSARIAL_REFERENCE_COLOR,
            others_color=_ADVERSARIAL_OTHERS_COLOR,
        )
    axes_row[1].set_ylabel("prediction")

    for ax, column_title in zip(axes_row, _ADVERSARIAL_COLUMN_TITLES):
        if is_top_row:
            ax.set_title(column_title)
        if not is_bottom_row:
            # One x axis label per column is enough and keeps the rows compact.
            ax.set_xlabel("")
    return legend_handles


def _populate_fig_s6(fig: Figure) -> None:
    """Draw supplementary figure S6 (two runs by four panels) onto ``fig``.

    Must be called inside a :func:`publication_style` context.

    Args:
        fig: An (empty) figure to populate.
    """
    grid = fig.add_gridspec(nrows=len(_ADVERSARIAL_RUNS), ncols=4)
    legend_handles: List[Artist] = []
    for row, (run_folder, row_label) in enumerate(_ADVERSARIAL_RUNS):
        axes_row = [fig.add_subplot(grid[row, column]) for column in range(4)]
        legend_handles = _draw_adversarial_row(
            axes_row,
            _load_adversarial_run(run_folder),
            is_top_row=row == 0,
            is_bottom_row=row == len(_ADVERSARIAL_RUNS) - 1,
        )
        for column, ax in enumerate(axes_row):
            panel_label(
                ax,
                "ABCDEFGH"[row * 4 + column],
                x=_ADVERSARIAL_PANEL_LABEL_X,
            )
        axes_row[0].text(
            _ROW_LABEL_X,
            0.5,
            row_label,
            transform=axes_row[0].transAxes,
            rotation=90,
            fontweight="bold",
            va="center",
            ha="center",
        )
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=len(legend_handles),
        frameon=False,
    )


def fig_s6() -> None:
    """Compose supplementary figure S6: sibling MSR models re-score the fronts.

    Every Pareto-front sequence of the gain-of-function and the loss-of-function
    run is re-scored with the 11 MSR models of the same training run that were not
    used for the optimization. Panels A and E pool all genes after normalizing each
    gene to the range its optimization model achieved; the remaining panels show
    the raw predictions of the closest, the median and the farthest agreeing gene,
    ranked by the mean normalized gap between the other models' median curve and
    the optimization model's front.
    """
    with publication_style():
        fig = plt.figure(
            figsize=figure_size_inches(DOUBLE_COLUMN_MM, 105.0), layout="constrained"
        )
        _populate_fig_s6(fig)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_publication_figure(
            fig, os.path.join(OUTPUT_DIR, "figS6_adversarial_reevaluation.svg")
        )
        plt.close(fig)


# ==================================== figure S1 =====================================

# Supplementary figure S1: figure 2 for Z. mays. Same keys as compose_plots_mpl's
# _FIG2_RUNS: raw evolution run folder for the Pareto fronts, stats JSON of
# get_stats_per_gene for the scatter and the histogram.
_ZEA_FIG2_RUNS: List[Dict[str, str]] = [
    {
        "row_label": "Maximization $\\it{Z.\\ mays}$",
        "y_label": "Maximum deepCRE prediction",
        "results_folder": (
            "/home/gernot/ARCitect/ARCs/dream/assays/Evolution_runs/dataset/"
            "paper_runs/single_mutation/"
            "maize_toolkit_msr_max_single_260225_023558_509964"
        ),
        "stats_json": (
            "/home/gernot/ARCitect/ARCs/dream/assays/Evo_run_analysis/dataset/"
            "paper_runs/single_mutation/zea_msr_max_single/"
            "stats_zea_msr_max_single.json"
        ),
    },
    {
        "row_label": "Minimization $\\it{Z.\\ mays}$",
        "y_label": "Minimum deepCRE prediction",
        "results_folder": (
            "/home/gernot/ARCitect/ARCs/dream/assays/Evolution_runs/dataset/"
            "paper_runs/single_mutation/"
            "maize_toolkit_msr_min_single_260224_233447_380062"
        ),
        "stats_json": (
            "/home/gernot/ARCitect/ARCs/dream/assays/Evo_run_analysis/dataset/"
            "paper_runs/single_mutation/zea_msr_min_single/"
            "stats_zea_msr_min_single.json"
        ),
    },
]


# Maximization (A. thaliana MSR model) of 100 random sequences plus four
# homopolymers (3000 x A/T/C/G), shown as the top row of figure S1.
_RANDOM_FIG2_RUN: Dict[str, str] = {
    "row_label": "Maximization\nrandom sequences",
    "y_label": "Maximum deepCRE prediction",
    "results_folder": (
        "/home/gernot/ARCitect/ARCs/dream/assays/Evolution_runs/dataset/"
        "paper_runs/single_mutation/"
        "random_sequences_max_msr_single_260224_122135_065103"
    ),
    "stats_json": (
        "/home/gernot/ARCitect/ARCs/dream/assays/Evo_run_analysis/dataset/"
        "paper_runs/single_mutation/random_max_msr_single/"
        "stats_random_max_msr_single.json"
    ),
}
# Poly-A, poly-T, poly-C and poly-G: they sit apart from the random sequences in
# the scatter (start or final fitness), so they get their own marker.
_HOMOPOLYMER_GENES = (
    "random_sequence_100_260224_134612_314833",
    "random_sequence_101_260224_134633_563364",
    "random_sequence_102_260224_134640_396735",
    "random_sequence_103_260224_134700_980695",
)


_BOLD_MATHTEXT = {
    "mathtext.fontset": "custom",
    "mathtext.it": "sans:italic:bold",
    "mathtext.rm": "sans:bold",
}


def fig_s1() -> None:
    """Compose supplementary figure S1: figure 2 for random sequences and Z. mays.

    Identical layout to figure 2 (scatter of start vs. final fitness, average
    normalized Pareto front, histogram of mutations at half max effect), drawn by
    its populate function: random-sequence max run on top (A-C, homopolymers as
    diamonds), then the maize max and min runs. Unlike figure 2, the Pareto
    fronts are shown over their full range.
    """
    # Row labels are bold; render their mathtext (italic species names) bold too.
    # matplotlib 3.7 has no \mathbfit, and the row labels are S1's only mathtext.
    with publication_style(), plt.rc_context(_BOLD_MATHTEXT):
        fig = plt.figure(
            figsize=figure_size_inches(DOUBLE_COLUMN_MM, 150.0), layout="constrained"
        )
        # Maize optimizes more slowly than A. thaliana, so fig 2's crop at 45
        # mutations would cut the fronts before they saturate: show the full range.
        _populate_fig2(
            fig,
            [_RANDOM_FIG2_RUN] + _ZEA_FIG2_RUNS,
            pareto_x_max=None,
            panel_letters=(("A", "B", "C"), ("D", "E", "F"), ("G", "H", "I")),
            marked_genes=_HOMOPOLYMER_GENES,
        )
        # Axes order: colorbar, then scatter, Pareto, histogram per row.
        scatter_ax, histogram_ax = fig.axes[1], fig.axes[3]
        scatter_ax.legend(
            handles=[
                Line2D([], [], linestyle="", marker="o", color="0.5", label="random"),
                Line2D(
                    [], [], linestyle="", marker="D", markerfacecolor="0.5",
                    markeredgecolor="black", label="homopolymer",
                ),
            ],
            loc="lower right",
        )
        # The random run has ~1/10 of the maize genes: give its histogram its own
        # y-scale instead of the shared one, which squashes it flat.
        histogram_ax.autoscale(axis="y")
        histogram_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_publication_figure(
            fig, os.path.join(OUTPUT_DIR, "figS1_fig2_zea.svg")
        )
        plt.close(fig)


# ==================================== figure S2 =====================================

# Supplementary figure S2: composition shift when an SSR model optimizes the genes
# of the other species (analysis by Julian). Summarized mutation JSONs (final
# generation 4999) of the two heterologous runs; each run also holds the unmutated
# genes, which serve as the "before" set. A species' native composition comes from all
# its annotated genes (analysis_julian/extract_native_genomes.sh).
_SSR_ANALYSIS_DIR = (
    "/home/gernot/ARCitect/ARCs/dream/assays/Evo_run_analysis/dataset/"
    "comparison_zea_ara/SSR_regular_extractionwindow/analysis_gernot"
)
_SSR_ARA_GENES_ZEA_MODEL = os.path.join(
    _SSR_ANALYSIS_DIR, "ara_genes_zea_model_ssr_regular",
    "all_mutated_sequences_ara_genes_zea_model_ssr_regular_gen4999.json",
)
_SSR_ZEA_GENES_ARA_MODEL = os.path.join(
    _SSR_ANALYSIS_DIR, "zea_genes_ara_model_ssr_regular",
    "all_mutated_sequences_zea_genes_ara_model_ssr_regular_gen4999.json",
)
_SSR_RUN_TITLES = {
    _SSR_ARA_GENES_ZEA_MODEL: "$\\it{A.\\ thaliana}$ genes × $\\it{Z.\\ mays}$ model",
    _SSR_ZEA_GENES_ARA_MODEL: "$\\it{Z.\\ mays}$ genes × $\\it{A.\\ thaliana}$ model",
}
_SSR_RUN_TICK_LABELS = {
    _SSR_ARA_GENES_ZEA_MODEL: "$\\it{A.\\ thaliana}$ genes\n× $\\it{Z.\\ mays}$ model",
    _SSR_ZEA_GENES_ARA_MODEL: "$\\it{Z.\\ mays}$ genes\n× $\\it{A.\\ thaliana}$ model",
}
_SSR_NATIVE_GENOMES_DIR = "/home/gernot/Code/PhD_Code/evo_result_analysis/src/workflows/analysis_julian/native_genomes"
_SSR_ARA_NATIVE = os.path.join(_SSR_NATIVE_GENOMES_DIR, "arabidopsis_all_genes.fa")
_SSR_ZEA_NATIVE = os.path.join(_SSR_NATIVE_GENOMES_DIR, "zea_all_genes.fa")
_SSR_N_BOOT = 1000
_SSR_N_NULL_DRAWS = 200
_SSR_SEED = 0
_SSR_BEFORE_COLOR = "0.75"
_SSR_AFTER_COLOR = "0.35"


def _ssr_composition_numbers() -> Dict:
    """Per-gene GC (%) of the four groups of panel C and the JSD summary of panel D."""
    ara_run = load_sequences(_SSR_ARA_GENES_ZEA_MODEL)
    zea_run = load_sequences(_SSR_ZEA_GENES_ARA_MODEL)
    gc_percent = {
        "A. thaliana genes, before": [100 * gc(g.reference_sequence) for g in ara_run.values()],
        "A. thaliana genes, optimized by Z. mays model": [100 * gc(g.mutated_sequence) for g in ara_run.values()],
        "Z. mays genes, optimized by A. thaliana model": [100 * gc(g.mutated_sequence) for g in zea_run.values()],
        "Z. mays genes, before": [100 * gc(g.reference_sequence) for g in zea_run.values()],
    }
    rng = np.random.default_rng(_SSR_SEED)
    ara_before = one_hot([g.reference_sequence for g in ara_run.values()])
    zea_before = one_hot([g.reference_sequence for g in zea_run.values()])
    ara_native = load_native_sequences(_SSR_ARA_NATIVE)
    zea_native = load_native_sequences(_SSR_ZEA_NATIVE)
    ara_native_profile = profile_from_counts(base_counts(ara_native))
    zea_native_profile = profile_from_counts(base_counts(zea_native))
    jsd_to_model_species = {
        # ara genes are compared with the Z. mays native composition and vice versa; the noise floor is the
        # mean JSD of as many randomly drawn native genes as the compared set holds
        _SSR_ARA_GENES_ZEA_MODEL: {
            **jsd_before_after(ara_before, one_hot([g.mutated_sequence for g in ara_run.values()]),
                               zea_native_profile, _SSR_N_BOOT, rng),
            "noise_floor": jsd_null(zea_native, zea_native_profile, len(ara_run), _SSR_N_NULL_DRAWS, rng),
        },
        _SSR_ZEA_GENES_ARA_MODEL: {
            **jsd_before_after(zea_before, one_hot([g.mutated_sequence for g in zea_run.values()]),
                               ara_native_profile, _SSR_N_BOOT, rng),
            "noise_floor": jsd_null(ara_native, ara_native_profile, len(zea_run), _SSR_N_NULL_DRAWS, rng),
        },
    }
    return {"gc_percent": gc_percent, "jsd": jsd_to_model_species}


def _print_ssr_numbers(numbers: Dict) -> None:
    """Print the plotted values, for comparison with Julian's report."""
    for group, values in numbers["gc_percent"].items():
        print(f"GC {group}: mean {np.mean(values):.2f} %")
    for run, summary in numbers["jsd"].items():
        print(f"JSD {os.path.basename(os.path.dirname(run))} to model-species native: "
              + ", ".join(f"{key} {value[0]:.5f} [{value[1]:.5f}, {value[2]:.5f}]"
                          for key, value in summary.items() if key != "noise_floor")
              + f", noise floor {summary['noise_floor']:.5f}")


def _draw_jsd_summary(ax: plt.Axes, jsd_summary: Dict) -> None:
    """Before/after mean JSD to the model species' native composition, 95 % CIs, noise floor as dashes."""
    for position, summary in enumerate(jsd_summary.values()):
        for offset, key, color in [(-0.12, "before", _SSR_BEFORE_COLOR), (0.12, "after", _SSR_AFTER_COLOR)]:
            value, low, high = summary[key]
            ax.errorbar(position + offset, value, yerr=[[value - low], [high - value]], fmt="o", color=color,
                        label=key if position == 0 else "_nolegend_")
        ax.plot([position - 0.3, position + 0.3], [summary["noise_floor"]] * 2, color="0.5", linestyle="--",
                label="noise floor" if position == 0 else "_nolegend_")
    ax.set_xticks(range(len(jsd_summary)))
    ax.set_xticklabels([_SSR_RUN_TICK_LABELS[run] for run in jsd_summary])
    ax.set_xlim(-0.6, len(jsd_summary) - 0.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("JSD to model species' native\ncomposition (bits)")
    ax.legend(frameon=False, loc="center")


def _populate_fig_s2(fig: Figure, numbers: Dict) -> None:
    """Draw S2: net-change lines (A, B), per-gene GC boxplots (C), JSD summary (D)."""
    # middle row: gap between top and bottom row that holds the shared A/C/G/T legend
    grid = fig.add_gridspec(nrows=3, ncols=2, height_ratios=[1.0, 0.12, 1.0])
    line_a, line_b, gc_ax, jsd_ax = [fig.add_subplot(grid[row, column]) for row in (0, 2) for column in range(2)]
    legend_ax = fig.add_subplot(grid[1, :])
    legend_ax.axis("off")
    for ax, run in zip([line_a, line_b], [_SSR_ARA_GENES_ZEA_MODEL, _SSR_ZEA_GENES_ARA_MODEL]):
        _, _, net_change_by_position = calculate_positional_nucleotide_change(run)
        make_line_plot_rolling_window(net_change_by_position, "unused_diff", "png", window_size=WINDOW_SIZE,
                                      titles=False, ax=ax, plot_sum=False)
        panel_legend = ax.get_legend()
        if panel_legend is not None:
            panel_legend.remove()
        ax.set_title(_SSR_RUN_TITLES[run])
    sync_axis_limits([line_a, line_b], sync_x=False)
    line_b.set_ylabel("")
    legend_ax.legend(handles=[Line2D([0], [0], color=COLORS[base], label=base) for base in "ACGT"],
                     ncol=4, frameon=False, loc="center")

    gc_percent = numbers["gc_percent"]
    gc_ax.boxplot(list(gc_percent.values()), patch_artist=True, boxprops={"facecolor": "white"},
                  flierprops={"markersize": 2}, medianprops={"color": "black"})
    gc_ax.set_xticks(range(1, len(gc_percent) + 1))
    gc_ax.set_xticklabels(["before", "optimized", "optimized", "before"])
    for center, species in [(1.5, "$\\it{A.\\ thaliana}$ genes"), (3.5, "$\\it{Z.\\ mays}$ genes")]:
        # x in data coordinates, y in axes fraction: centred under each pair of boxes
        gc_ax.text(center, -0.14, species, transform=gc_ax.get_xaxis_transform(), ha="center", va="top")
    gc_ax.set_ylabel("GC content per gene (%)")

    _draw_jsd_summary(jsd_ax, numbers["jsd"])
    for ax, letter in zip([line_a, line_b, gc_ax, jsd_ax], "ABCD"):
        panel_label(ax, letter)


def fig_s2() -> None:
    """Compose supplementary figure S2: SSR models shift heterologous genes toward their own species' composition.

    Top: rolling-mean (31 bp) net nucleotide change of the max-fitness sequences
    when the Z. mays model optimizes A. thaliana genes (A) and vice versa (B).
    Bottom: per-gene GC content before and after the heterologous optimization (C),
    and the mean per-window Jensen-Shannon divergence between the genes' pooled
    composition and the native composition (all annotated genes) of the model's
    species, before and after optimization, with 95 % gene-bootstrap CIs and the
    noise floor of equally many random native genes (D).
    """
    numbers = _ssr_composition_numbers()
    _print_ssr_numbers(numbers)
    with publication_style():
        fig = plt.figure(figsize=figure_size_inches(DOUBLE_COLUMN_MM, 120.0), layout="constrained")
        _populate_fig_s2(fig, numbers)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        save_publication_figure(fig, os.path.join(OUTPUT_DIR, "figS2_ssr_composition_shift.svg"))
        plt.close(fig)


# ====================================== main ========================================

# Figure S5 comes from a colleague and is not composed here.
SUPPLEMENTARY_FIGURES: List = [fig_s1, fig_s2, fig_s3, fig_s4, fig_s6]


def main() -> None:
    """Render every supplementary figure into :data:`OUTPUT_DIR`."""
    # for figure_function in SUPPLEMENTARY_FIGURES:
    #     figure_function()
    #     print(f"Rendered {figure_function.__name__}")
    fig_s1()


if __name__ == "__main__":
    main()
