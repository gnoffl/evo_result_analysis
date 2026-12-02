"""Tests for workflows.mutation_epistasis.summarize_epistasis."""

import math
import os
import tempfile
import unittest

import pandas as pd

from workflows.mutation_epistasis import summarize_epistasis as summary


def make_singles() -> pd.DataFrame:
    return pd.DataFrame({
        "gene": ["g1", "g1", "g2"],
        "single_effect": [0.1, 0.2, -0.3],
        "reference_prediction": [0.1, 0.1, 0.5],
        "endpoint_prediction": [0.6, 0.6, 0.4],
    })


def make_pairs() -> pd.DataFrame:
    return pd.DataFrame({"distance": [5, 50, 500], "epistasis": [0.2, -0.1, 0.0]})


class TestGeneAdditivity(unittest.TestCase):
    def test_sum_and_endpoint_effect(self):
        genes = summary.gene_additivity(make_singles())
        self.assertAlmostEqual(genes.loc["g1", "sum_of_single_effects"], 0.3)
        self.assertAlmostEqual(genes.loc["g1", "endpoint_effect"], 0.5)
        self.assertAlmostEqual(genes.loc["g2", "endpoint_effect"], -0.1)
        self.assertEqual(genes.loc["g1", "number_of_mutations"], 2)


class TestRunSummary(unittest.TestCase):
    def test_values(self):
        result = summary.run_summary(make_singles(), make_pairs())
        self.assertEqual(result["genes"], 2)
        self.assertAlmostEqual(result["median_abs_epistasis"], 0.1)
        self.assertAlmostEqual(result["fraction_epistasis_positive"], 1 / 3)
        self.assertAlmostEqual(result["median_abs_single_effect"], 0.2)


class TestMedianAbsEpistasisByDistance(unittest.TestCase):
    def test_bins(self):
        by_distance = summary.median_abs_epistasis_by_distance(make_pairs())
        self.assertEqual(len(by_distance), len(summary.DISTANCE_BINS) - 1)
        self.assertAlmostEqual(by_distance.iloc[0], 0.2)  # (0, 10]
        self.assertAlmostEqual(by_distance.iloc[2], 0.1)  # (30, 100]
        self.assertTrue(pd.isna(by_distance.iloc[1]))  # (10, 30] empty


def make_prediction_tables():
    """One single and one pair, with predictions 0.5 (reference), 0.75 (singles a, b), 0.9 (pair)."""
    singles = pd.DataFrame({"reference_prediction": [0.5], "single_prediction": [0.9], "endpoint_prediction": [0.9]})
    pairs = pd.DataFrame({
        "reference_prediction": [0.5], "single_prediction_a": [0.75], "single_prediction_b": [0.75],
        "pair_prediction": [0.9],
    })
    return singles, pairs


class TestAddEffects(unittest.TestCase):
    def test_effects_and_epistasis(self):
        singles, pairs = summary.add_effects(*make_prediction_tables())
        self.assertAlmostEqual(singles["single_effect"].iloc[0], 0.4)
        self.assertAlmostEqual(pairs["single_effect_a"].iloc[0], 0.25)
        self.assertAlmostEqual(pairs["pair_effect"].iloc[0], 0.4)
        self.assertAlmostEqual(pairs["epistasis"].iloc[0], -0.1)  # 0.9 - 0.75 - 0.75 + 0.5


class TestToLogitScale(unittest.TestCase):
    def test_additive_on_logit_scale(self):
        singles, pairs = make_prediction_tables()
        # logits: ref 0, a = b = log(3), pair log(9) = log(3) + log(3) -> additive on the logit scale
        logit_singles, logit_pairs = summary.add_effects(*summary.to_logit_scale(singles, pairs))
        self.assertAlmostEqual(logit_singles["single_effect"].iloc[0], math.log(9))
        self.assertAlmostEqual(logit_pairs["epistasis"].iloc[0], 0.0)
        self.assertEqual(pairs["pair_prediction"].iloc[0], 0.9)  # input left unchanged


class TestRankGenes(unittest.TestCase):
    def test_lof_direction_ranks_more_negative_endpoint_first(self):
        singles = pd.DataFrame({
            "gene": ["g1", "g1", "g2"],
            "single_effect": [-1.0, -1.0, -1.0],
            "reference_prediction": [4.0, 4.0, 4.0],
            "endpoint_prediction": [1.0, 1.0, -2.0],
        })
        genes = summary.rank_genes(singles, direction=-1)
        self.assertEqual(genes.index.tolist(), ["g2", "g1"])
        self.assertAlmostEqual(genes.loc["g2", "cooperativity"], 5.0)  # -1 * (-6 - (-1))
        self.assertAlmostEqual(genes.loc["g1", "cooperativity"], 1.0)  # -1 * (-3 - (-2))


class TestTopPairs(unittest.TestCase):
    def test_signed_effects_and_order(self):
        pairs = pd.DataFrame({
            "gene": ["g1", "g1"], "position_a": [10, 20], "position_b": [11, 30], "distance": [1, 10],
            "single_effect_a": [-0.5, 0.0], "single_effect_b": [0.0, 0.0], "pair_effect": [-1.5, 0.1],
            "epistasis": [-1.0, 0.1],
        })
        top = summary.top_pairs(pairs, direction=-1)
        self.assertEqual(top["position_a"].tolist(), [10, 20])
        self.assertEqual(top["cooperativity"].tolist(), [1.0, -0.1])
        self.assertEqual(top["single_effect_a"].tolist(), [0.5, 0.0])
        pd.testing.assert_series_equal(top["pair_effect"], pd.Series([1.5, -0.1], name="pair_effect"))


class TestPlotOverview(unittest.TestCase):
    def test_writes_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "overview.png")
            summary.plot_overview({"run": (make_singles(), make_pairs())}, path, "title")
            self.assertTrue(os.path.isfile(path))


if __name__ == "__main__":
    unittest.main()
