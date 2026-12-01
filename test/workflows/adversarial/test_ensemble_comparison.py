"""Tests for workflows.adversarial.ensemble_comparison."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

# reevaluate imports the evolution package only inside functions.
sys.modules.setdefault("evolution", MagicMock())
sys.modules.setdefault("evolution.load_models", MagicMock())
sys.modules.setdefault("evolution.sequences", MagicMock())

from workflows.adversarial import ensemble_comparison  # noqa: E402

ATHA = "prediction_X_A_thaliana_msr_m"
BONE = "prediction_X_B_one_msr_m"
CTWO = "prediction_X_C_two_msr_m"
DTHREE = "prediction_X_D_three_msr_m"
HALF_MODELS = "X_B_one_msr_m;X_C_two_msr_m"


def front_rows(gene_id: str, optimization_model: str, rows: list) -> pd.DataFrame:
    """Rows of (mutation_count, original_fitness, D_three prediction); other models fixed at 0.5."""
    return pd.DataFrame(
        [
            {"gene_id": gene_id, "mutation_count": count, "optimization_model": optimization_model,
             "original_fitness": fitness, ATHA: 0.5, BONE: 0.5, CTWO: 0.5, DTHREE: held_out}
            for count, fitness, held_out in rows
        ]
    )


class TestLoadStats(unittest.TestCase):
    def test_ensemble_and_single_folders(self):
        with tempfile.TemporaryDirectory() as root:
            for subfolder, name in [("ensemble", "GOF_single_ensemble"), ("GOF", "GOF_single")]:
                os.makedirs(os.path.join(root, subfolder, name))
                with open(os.path.join(root, subfolder, name, f"stats_{name}.json"), "w") as stats_file:
                    json.dump({"g1": {"final_fitness": 0.9, "num_mutations_half_max_effect": 3}}, stats_file)

            with patch.object(ensemble_comparison, "ANALYSIS_ROOT", root):
                ensemble = ensemble_comparison.load_stats("GOF_single_ensemble")
                single = ensemble_comparison.load_stats("GOF_single")

        self.assertEqual(["GOF_single_ensemble"], list(ensemble["run"]))
        self.assertEqual(["GOF_single"], list(single["run"]))
        self.assertEqual(3, single.loc["g1", "num_mutations_half_max_effect"])


class TestAddSpread(unittest.TestCase):
    def test_measures(self):
        predictions = pd.DataFrame({"gene_id": ["g"], "prediction_a": [0.0], "prediction_b": [1.0],
                                    "prediction_c": [2.0], "prediction_d": [3.0]})

        spread = ensemble_comparison.add_spread(predictions)

        self.assertAlmostEqual(3.0, spread.loc[0, "range"])
        self.assertAlmostEqual(1.5, spread.loc[0, "iqr"])
        self.assertAlmostEqual(pd.Series([0.0, 1.0, 2.0, 3.0]).std(), spread.loc[0, "std"])


class TestHeldOutColumns(unittest.TestCase):
    def test_excludes_optimization_models_and_single_model_species(self):
        held_out = ensemble_comparison.held_out_columns(HALF_MODELS, [ATHA, BONE, CTWO, DTHREE])

        self.assertEqual([DTHREE], held_out)


class TestHeldOutGaps(unittest.TestCase):
    def test_gaps_on_shared_counts_with_half_held_out_set(self):
        half = front_rows("g", HALF_MODELS, [(0, 0.5, 0.4), (1, 0.9, 0.5)])
        single = pd.concat([
            front_rows("g", "X_A_thaliana_msr_m", [(0, 0.6, 0.4), (1, 0.95, 0.45), (2, 0.99, 0.4)]),
            front_rows("other_gene", "X_A_thaliana_msr_m", [(0, 0.6, 0.4)]),
        ])

        gaps = ensemble_comparison.held_out_gaps(half, single)

        self.assertEqual([0, 1], list(gaps["mutation_count"]))
        self.assertEqual([0.1, 0.4], list(gaps["gap_half"].round(6)))
        self.assertEqual([0.2, 0.5], list(gaps["gap_single"].round(6)))


class TestPerGeneGapTest(unittest.TestCase):
    def test_mean_gap_and_change_from_reference(self):
        gaps = pd.DataFrame({
            "gene_id": ["a", "a", "a", "b", "b", "c", "c"],
            "mutation_count": [0, 1, 2, 0, 1, 0, 1],
            "gap_half": [0.1, 0.2, 0.4, 0.0, 0.1, 0.0, 0.2],
            "gap_single": [0.2, 0.5, 0.7, 0.1, 0.4, 0.1, 0.6],
        })

        result = ensemble_comparison.per_gene_gap_test(gaps)

        self.assertEqual(3, result["n_genes"])
        self.assertAlmostEqual(0.2, result["mean_gap_half_median"])  # per gene: 0.3, 0.1, 0.2
        self.assertAlmostEqual(0.6, result["mean_gap_single_median"])  # per gene: 0.6, 0.4, 0.6
        self.assertAlmostEqual(0.2, result["mean_gap_change_half_median"])  # per gene: 0.2, 0.1, 0.2
        self.assertAlmostEqual(0.4, result["mean_gap_change_single_median"])  # per gene: 0.4, 0.3, 0.5
        self.assertTrue(0 < result["mean_gap_wilcoxon_p"] <= 1)


if __name__ == "__main__":
    unittest.main()
