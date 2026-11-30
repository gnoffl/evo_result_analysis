"""Tests for the figure-composition helpers in ``compose_plots_mpl``.

Only the lightweight, data-driven helpers are exercised here; the ``_populate_*``
and ``figN`` functions run the full deepCRE prediction pipelines (TensorFlow
model loads, reference-window scans) and are not unit-tested, except for
``_populate_fig2``'s ``runs`` parameter with its plot functions mocked.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from analysis.motives.deepcis_visualize import MUTATION_MARKER_COLOR
from workflows.paper_plots.compose_plots_mpl import (
    GOF_UNCONSTRAINED_RUN_DIR,
    GOF_VCF_DIR,
    LOF_UNCONSTRAINED_RUN_DIR,
    LOF_VCF_DIR,
    _FIG3_TF_RUNS,
    _FIG4_DEEPCIS_GENE,
    _FIG4_DEEPCIS_MUTATION_COLOR,
    _FIG4_DEEPCIS_MUTATION_COUNT,
    _FIG4_DEEPCIS_OPTIMIZED_COLOR,
    _FIG4_DEEPCIS_OPTIMIZED_WIDTH,
    _FIG4_DEEPCIS_REFERENCE_WIDTH,
    _FIG4_DEEPCIS_TF,
    _PARETO_X_MAX,
    _actual_mutation_allowance_dataframe,
    _draw_fig4_deepcis_track,
    _fig4_introduced_mutation_positions,
    _legend_below_keeping_entries,
    _move_legend_below,
    _populate_fig2,
    _restyle_fig4_deepcis_lines,
)

_MODULE = "workflows.paper_plots.compose_plots_mpl"


class ActualMutationAllowanceDataframeTest(unittest.TestCase):
    """Behaviour of the figure-4 panel-J data assembly helper."""

    def test_counts_both_gene_sets_from_their_own_run_and_vcf_dirs(self) -> None:
        # Arrange: stub the scanning helpers so no run directory is touched.
        gof_counts = pd.DataFrame({"gene": ["g1"], "region": ["promoter"]})
        lof_counts = pd.DataFrame({"gene": ["g2"], "region": ["terminator"]})
        combined = pd.DataFrame({"gene": ["g1", "g2"], "percent_allowed": [10.0, 20.0]})
        module = "workflows.paper_plots.compose_plots_mpl"

        with patch(f"{module}.load_vcf_positions_by_gene") as load_positions, patch(
            f"{module}.collect_actual_mutation_region_counts"
        ) as collect_counts, patch(f"{module}.build_group_dataframe") as build_frame:
            load_positions.side_effect = lambda vcf_dir: {"positions": vcf_dir}
            collect_counts.side_effect = [gof_counts, lof_counts]
            build_frame.return_value = combined

            # Act
            result = _actual_mutation_allowance_dataframe()

        # Assert: GOF then LOF, each with its own unconstrained run and VCF dir.
        self.assertIs(result, combined)
        self.assertEqual(
            [call.args[0] for call in collect_counts.call_args_list],
            [GOF_UNCONSTRAINED_RUN_DIR, LOF_UNCONSTRAINED_RUN_DIR],
        )
        self.assertEqual(
            [call.args[0] for call in load_positions.call_args_list],
            [GOF_VCF_DIR, LOF_VCF_DIR],
        )
        build_frame.assert_called_once_with(gof_counts, lof_counts)


class MoveLegendBelowTest(unittest.TestCase):
    """Behaviour of the bottom-row legend repositioning helper."""

    def setUp(self) -> None:
        self.figure, self.ax = plt.subplots()

    def tearDown(self) -> None:
        plt.close(self.figure)

    def test_redraws_legend_below_axes_in_one_row(self) -> None:
        # Arrange: two labelled artists and a titled inside-the-axes legend.
        self.ax.plot([0, 1], [0, 1], label="first")
        self.ax.plot([0, 1], [1, 0], label="second")
        self.ax.legend(loc="upper right", title="Condition")

        # Act
        _move_legend_below(self.ax)

        # Assert: one frameless untitled legend below the axes, all entries kept.
        legend = self.ax.get_legend()
        self.assertIsNotNone(legend)
        self.assertEqual(legend.get_title().get_text(), "")
        self.assertEqual(
            [text.get_text() for text in legend.get_texts()], ["first", "second"]
        )
        self.assertFalse(legend.get_frame_on())
        self.assertLess(legend.get_bbox_to_anchor().y1, 0)

    def test_no_legend_is_left_alone(self) -> None:
        # Act / Assert: no legend to move, and none created.
        _move_legend_below(self.ax)
        self.assertIsNone(self.ax.get_legend())


class Fig4DeepcisTrackTest(unittest.TestCase):
    """Behaviour of the panel-K deepCIS track helpers."""

    def setUp(self) -> None:
        self.figure, self.ax = plt.subplots()

    def tearDown(self) -> None:
        plt.close(self.figure)

    def test_restyle_thins_reference_and_dashes_optimized(self) -> None:
        # Arrange
        reference_line, = self.ax.plot([0, 1], [0, 1], label="Reference", linewidth=2)
        optimized_line, = self.ax.plot([0, 1], [1, 0], label="Optimized", linewidth=2)

        # Act
        _restyle_fig4_deepcis_lines(self.ax)

        # Assert
        self.assertEqual(
            reference_line.get_linewidth(), _FIG4_DEEPCIS_REFERENCE_WIDTH
        )
        self.assertEqual(
            optimized_line.get_linewidth(), _FIG4_DEEPCIS_OPTIMIZED_WIDTH
        )
        self.assertEqual(reference_line.get_linestyle(), "-")
        self.assertNotEqual(optimized_line.get_linestyle(), "-")
        self.assertEqual(optimized_line.get_color(), _FIG4_DEEPCIS_OPTIMIZED_COLOR)

    def test_restyle_recolors_mutation_markers_and_their_legend_proxy(self) -> None:
        # Arrange: a mutation marker (standalone colour) plus a TSS/TTS marker
        # (a different colour, which must be left alone) and a legend carrying
        # the mutation markers' off-axes proxy handle.
        self.ax.axvline(x=0.5, color=MUTATION_MARKER_COLOR, label="_nolegend_")
        tss_marker = self.ax.axvline(x=0.2, color="#2f4f4f", label="_nolegend_")
        proxy = Line2D([0], [0], color=MUTATION_MARKER_COLOR, label="Mutations")
        self.ax.legend(handles=[proxy])

        # Act
        _restyle_fig4_deepcis_lines(self.ax)

        # Assert
        marker_colors = {
            line.get_color()
            for line in self.ax.get_lines()
            if line.get_label() == "_nolegend_"
        }
        self.assertEqual(marker_colors, {_FIG4_DEEPCIS_MUTATION_COLOR, "#2f4f4f"})
        self.assertEqual(tss_marker.get_color(), "#2f4f4f")
        self.assertEqual(
            self.ax.get_legend().legend_handles[0].get_color(),  # type: ignore
            _FIG4_DEEPCIS_MUTATION_COLOR,
        )

    def test_legend_below_keeps_proxy_entries_and_refreshes_live_handles(self) -> None:
        # Arrange: one real curve plus a proxy entry with no artist on the axes.
        curve, = self.ax.plot([0, 1], [0, 1], label="Optimized", linewidth=2)
        proxy = Line2D([0], [0], color="red", label="Introduced mutations")
        self.ax.legend(handles=[curve, proxy], loc="upper right")
        curve.set_dashes((3.0, 1.5))

        # Act
        _legend_below_keeping_entries(self.ax)

        # Assert: both entries survive, and the curve's handle is the live artist,
        # so its swatch shows the dashes applied after the first legend was built.
        legend = self.ax.get_legend()
        self.assertEqual(
            [text.get_text() for text in legend.get_texts()],
            ["Optimized", "Introduced mutations"],
        )
        # Matplotlib draws a copy of the handed artist, so the identity is not
        # preserved; what matters is that the copy carries the current style.
        self.assertEqual(legend.legend_handles[0].get_linestyle(), "--")
        self.assertFalse(legend.get_frame_on())
        self.assertLess(legend.get_bbox_to_anchor().y1, 0)

    def test_legend_below_without_legend_is_a_no_op(self) -> None:
        # Act / Assert
        _legend_below_keeping_entries(self.ax)
        self.assertIsNone(self.ax.get_legend())

    def test_mutation_positions_are_one_based_front_member_positions(self) -> None:
        # Arrange: a stub front member carrying 0-based mutation positions.
        member = SimpleNamespace(mutations=[(1148, "A", "C"), (803, "G", "C")])

        # Act
        with patch(
            "workflows.paper_plots.compose_plots_mpl.MutationsGene"
        ) as mutations_gene, patch(
            "workflows.paper_plots.compose_plots_mpl.find_front_member",
            return_value=member,
        ) as find_member:
            positions = _fig4_introduced_mutation_positions()

        # Assert
        self.assertEqual(positions, [804.0, 1149.0])
        mutations_gene.assert_called_once()
        self.assertEqual(
            find_member.call_args.args[1], _FIG4_DEEPCIS_MUTATION_COUNT
        )

    def test_track_draws_both_curves_and_the_mutation_markers(self) -> None:
        # Arrange: a two-window scan frame standing in for the real scan CSV.
        scan_frame = pd.DataFrame(
            {
                "gene": [_FIG4_DEEPCIS_GENE] * 4,
                "sequence_type": [
                    "reference",
                    "reference",
                    "optimized",
                    "optimized",
                ],
                "window_start": [0, 50, 0, 50],
                "window_end": [250, 300, 250, 300],
                "contains_padding": [False] * 4,
                _FIG4_DEEPCIS_TF: [0.1, 0.5, 0.2, 0.6],
            }
        )

        # Act
        with patch(
            "workflows.paper_plots.compose_plots_mpl.pd.read_csv",
            return_value=scan_frame,
        ), patch(
            "workflows.paper_plots.compose_plots_mpl."
            "_fig4_introduced_mutation_positions",
            return_value=[100.0, 200.0],
        ):
            _draw_fig4_deepcis_track(self.ax)

        # Assert: no difference curve (y stays in 0..1), markers drawn, no grid.
        labels = [
            line.get_label()
            for line in self.ax.get_lines()
            if not str(line.get_label()).startswith("_")
        ]
        self.assertEqual(labels, ["Reference", "Optimized"])
        self.assertEqual(self.ax.get_ylim(), (0.0, 1.0))
        marker_positions = sorted(
            line.get_xdata()[0]
            for line in self.ax.lines
            if line.get_color() == _FIG4_DEEPCIS_MUTATION_COLOR
        )
        self.assertEqual(marker_positions, [100.0, 200.0])
        self.assertIn(_FIG4_DEEPCIS_TF, self.ax.get_ylabel())

    def test_track_raises_when_the_gene_is_missing_from_the_scan(self) -> None:
        # Arrange
        scan_frame = pd.DataFrame({"gene": ["some_other_gene"]})

        # Act / Assert
        with patch(
            "workflows.paper_plots.compose_plots_mpl.pd.read_csv",
            return_value=scan_frame,
        ):
            with self.assertRaises(ValueError):
                _draw_fig4_deepcis_track(self.ax)


def _fake_scatter(stats: dict, *args, ax: plt.Axes, **kwargs):
    """Stand in for ``draw_visualize_start_vs_max_fitness_by_mutations``."""
    return ax.scatter([0.0, 1.0], [0.0, 1.0], c=[0.0, 1.0])


def _fake_pareto_front(results_folder: str, *args, ax: plt.Axes, **kwargs) -> None:
    """Stand in for ``show_average_pareto_front``: a front over 0..90 mutations."""
    ax.plot([0.0, 90.0], [0.0, 1.0])


_FAKE_FIG2_RUNS = [
    {
        "row_label": label,
        "y_label": f"{label} y",
        "results_folder": f"/runs/{label}",
        "stats_json": f"/stats/{label}.json",
    }
    for label in ("maximization", "minimization")
]

# Axes order in the figure: colorbar, then scatter, Pareto, histogram per row.
_FIG2_SCATTER_AXES = (1, 4)
_FIG2_PARETO_AXES = (2, 5)


class PopulateFig2RunsTest(unittest.TestCase):
    """``_populate_fig2`` draws whichever runs and Pareto x range it is given."""

    def _populate(self, **kwargs) -> tuple:
        """Draw figure 2 with mocked plot inputs; return figure and the mocks."""
        figure = plt.figure(layout="constrained")
        self.addCleanup(plt.close, figure)
        with patch(
            f"{_MODULE}._load_stats",
            return_value={"gene": {"num_mutations_half_max_effect": 3}},
        ) as load_stats, patch(
            f"{_MODULE}.draw_visualize_start_vs_max_fitness_by_mutations",
            side_effect=_fake_scatter,
        ), patch(
            f"{_MODULE}.show_average_pareto_front", side_effect=_fake_pareto_front
        ) as pareto, patch(
            f"{_MODULE}.hist_half_max_mutations"
        ):
            _populate_fig2(figure, _FAKE_FIG2_RUNS, **kwargs)
        return figure, load_stats, pareto

    def test_reads_the_given_runs(self) -> None:
        figure, load_stats, pareto = self._populate()

        self.assertEqual(
            [call.args[0] for call in load_stats.call_args_list],
            ["/stats/maximization.json", "/stats/minimization.json"],
        )
        self.assertEqual(
            [call.args[0] for call in pareto.call_args_list],
            ["/runs/maximization", "/runs/minimization"],
        )
        scatter_y_labels = [figure.axes[index].get_ylabel() for index in _FIG2_SCATTER_AXES]
        self.assertEqual(scatter_y_labels, ["maximization y", "minimization y"])

    def test_crops_the_pareto_fronts_by_default(self) -> None:
        figure, _, _ = self._populate()

        for index in _FIG2_PARETO_AXES:
            self.assertEqual(figure.axes[index].get_xlim()[1], _PARETO_X_MAX)

    def test_shows_the_full_pareto_range_without_a_crop(self) -> None:
        figure, _, _ = self._populate(pareto_x_max=None)

        for index in _FIG2_PARETO_AXES:
            self.assertGreaterEqual(figure.axes[index].get_xlim()[1], 90.0)

    def test_draws_one_row_per_run_with_the_given_letters(self) -> None:
        figure = plt.figure(layout="constrained")
        self.addCleanup(plt.close, figure)
        runs = _FAKE_FIG2_RUNS + [dict(_FAKE_FIG2_RUNS[0], row_label="third")]
        with patch(
            f"{_MODULE}._load_stats",
            return_value={"gene": {"num_mutations_half_max_effect": 3}},
        ), patch(
            f"{_MODULE}.draw_visualize_start_vs_max_fitness_by_mutations",
            side_effect=_fake_scatter,
        ), patch(
            f"{_MODULE}.show_average_pareto_front", side_effect=_fake_pareto_front
        ), patch(
            f"{_MODULE}.hist_half_max_mutations"
        ), patch(f"{_MODULE}.panel_label") as panel_label:
            _populate_fig2(
                figure,
                runs,
                panel_letters=(("A", "B", "C"), ("D", "E", "F"), ("G", "H", "I")),
            )

        # Colorbar plus three panels per run.
        self.assertEqual(len(figure.axes), 1 + 3 * len(runs))
        self.assertEqual(
            [call.args[1] for call in panel_label.call_args_list], list("ABCDEFGHI")
        )

    def test_marked_genes_get_their_own_scatter_marker(self) -> None:
        figure = plt.figure(layout="constrained")
        self.addCleanup(plt.close, figure)
        stats = {
            gene: {
                "start_fitness": 0.1,
                "final_fitness": 0.9,
                "num_mutations_half_max_effect": 3,
            }
            for gene in ("plain", "marked")
        }
        with patch(f"{_MODULE}._load_stats", return_value=stats), patch(
            f"{_MODULE}.draw_visualize_start_vs_max_fitness_by_mutations",
            side_effect=_fake_scatter,
        ) as scatter, patch(
            f"{_MODULE}.show_average_pareto_front", side_effect=_fake_pareto_front
        ), patch(
            f"{_MODULE}.hist_half_max_mutations"
        ) as hist:
            _populate_fig2(figure, _FAKE_FIG2_RUNS, marked_genes=("marked",))

        # The generic scatter omits the marked gene; the histogram keeps it.
        self.assertEqual(list(scatter.call_args.args[0]), ["plain"])
        self.assertEqual(list(hist.call_args.args[0]), ["plain", "marked"])
        marked_collection = figure.axes[_FIG2_SCATTER_AXES[0]].collections[1]
        self.assertEqual(len(marked_collection.get_offsets()), 1)


class Fig3TfRunsTest(unittest.TestCase):
    """Figure 3G labels the gene sets with their manuscript names."""

    def test_run_labels(self) -> None:
        self.assertEqual(
            [label for _, label in _FIG3_TF_RUNS], ["ara max", "UT", "ara min", "DT"]
        )


if __name__ == "__main__":
    unittest.main()
