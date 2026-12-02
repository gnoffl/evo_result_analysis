"""Tests for the unconstrained-vs-natural example-gene Pareto series."""

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from workflows.evo_alg_pooled_plots.example_gene_pareto.unconstrained_comparison import (  # noqa: E402
    front_file_names,
    load_colored_fronts,
    save_series,
)
from workflows.evo_alg_pooled_plots.example_gene_pareto import example_gene_pareto as natural


class TestFrontFileNames(unittest.TestCase):
    def test_zero_padded_names_plus_final(self) -> None:
        self.assertEqual(
            front_file_names([1, 200]),
            ["pareto_front_gen_00001.json", "pareto_front_gen_00200.json", "pareto_front.json"],
        )


class TestLoadAndSave(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name)
        fronts = {
            "pareto_front_gen_00005.json": [["A", 0.1, 0], ["C", 0.4, 2]],
            "pareto_front.json": [["A", 0.1, 0], ["G", 0.9, 3]],
        }
        for name, entries in fronts.items():
            (self.run_dir / name).write_text(json.dumps(entries))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_load_orders_final_last(self) -> None:
        fronts = load_colored_fronts(self.run_dir, front_file_names([5]))
        self.assertEqual([front[0] for front in fronts], ["Gen 5", "Final"])
        self.assertEqual(fronts[1][1:3], ([0, 3], [0.1, 0.9]))

    def test_save_series_writes_one_frame_per_front_plus_start(self) -> None:
        fronts = load_colored_fronts(self.run_dir, front_file_names([5]))
        output_dir = self.run_dir / "out"
        save_series(fronts, ([0], [0.1]), ((-1, 4), (0, 1)), output_dir)
        self.assertEqual(len(list(output_dir.iterdir())), 3)

    def test_reference_adds_one_extra_frame(self) -> None:
        fronts = load_colored_fronts(self.run_dir, front_file_names([5]))
        output_dir = self.run_dir / "out"
        save_series(
            fronts, ([0], [0.1]), ((-1, 4), (0, 1)), output_dir, reference=([1], [0.5])
        )
        names = sorted(path.name for path in output_dir.iterdir())
        self.assertEqual(len(names), 4)
        self.assertEqual(names[-1], f"step_03_unconstrained_reference.{natural.OUTPUT_FORMAT}")


if __name__ == "__main__":
    unittest.main()
