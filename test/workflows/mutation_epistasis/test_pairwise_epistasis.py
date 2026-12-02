"""Tests for workflows.mutation_epistasis.pairwise_epistasis."""

import json
import os
import tempfile
import unittest

import numpy as np

from analysis.mutations.summarize_mutations import MutatedSequence
from workflows.mutation_epistasis import pairwise_epistasis as epistasis

REFERENCE = "ACGTACGTAC"


class TestLoadEndpoints(unittest.TestCase):
    def test_most_mutated_entry_first_on_ties(self):
        data = {"gene_1": {"reference_sequence": REFERENCE, "19999": ["0AC|0.2", "0AC2GT|0.9", "1CA2GA|0.8"]}}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mutations.json")
            with open(path, "w") as json_file:
                json.dump(data, json_file)
            endpoints = epistasis.load_endpoints(path)
        self.assertEqual(endpoints["gene_1"].mutations, [(0, "A", "C"), (2, "G", "T")])
        self.assertEqual(endpoints["gene_1"].reference_sequence, REFERENCE)


class TestVariantMutationSets(unittest.TestCase):
    def test_order_and_count(self):
        sets = epistasis.variant_mutation_sets(3)
        self.assertEqual(sets, [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])

    def test_count_for_ninety_mutations(self):
        self.assertEqual(len(epistasis.variant_mutation_sets(90)), 1 + 90 + 90 * 89 // 2 + 1)


class TestEncodeVariants(unittest.TestCase):
    def test_variants_match_applied_mutations(self):
        mutations = [(0, "A", "C"), (2, "G", "T"), (9, "C", "A")]
        sets = epistasis.variant_mutation_sets(len(mutations))
        batch = epistasis.encode_variants(REFERENCE, mutations, sets)
        self.assertEqual(batch.shape, (len(sets), len(REFERENCE), 4))
        for variant, mutation_indices in zip(batch, sets):
            expected = list(REFERENCE)
            for index in mutation_indices:
                expected[mutations[index][0]] = mutations[index][2]
            np.testing.assert_array_equal(variant, epistasis.one_hot_encode("".join(expected)))


class TestBuildTables(unittest.TestCase):
    def setUp(self):
        self.endpoint = MutatedSequence.from_string(REFERENCE, "0AC2GT9CA|0.95")
        # order: reference, singles a0 a1 a2, pairs (0,1) (0,2) (1,2), endpoint
        self.predictions = np.array([0.1, 0.2, 0.3, 0.4, 0.4, 0.6, 0.9, 0.95])

    def test_singles(self):
        singles, _ = epistasis.build_tables("gene_1", self.endpoint, self.predictions)
        self.assertEqual(singles["position"].tolist(), [0, 2, 9])
        self.assertEqual(singles["single_prediction"].tolist(), [0.2, 0.3, 0.4])
        self.assertTrue((singles["reference_prediction"] == 0.1).all())
        self.assertTrue((singles["endpoint_prediction"] == 0.95).all())
        self.assertTrue((singles["stored_endpoint_fitness"] == 0.95).all())

    def test_pairs(self):
        _, pairs = epistasis.build_tables("gene_1", self.endpoint, self.predictions)
        self.assertEqual(pairs[["position_a", "position_b"]].values.tolist(), [[0, 2], [0, 9], [2, 9]])
        self.assertEqual(pairs["distance"].tolist(), [2, 9, 7])
        self.assertEqual(pairs["single_prediction_a"].tolist(), [0.2, 0.2, 0.3])
        self.assertEqual(pairs["single_prediction_b"].tolist(), [0.3, 0.4, 0.4])
        self.assertEqual(pairs["pair_prediction"].tolist(), [0.4, 0.6, 0.9])

    def test_single_mutation_gives_empty_pairs(self):
        endpoint = MutatedSequence.from_string(REFERENCE, "0AC|0.5")
        singles, pairs = epistasis.build_tables("gene_1", endpoint, np.array([0.1, 0.5, 0.5]))
        self.assertEqual(len(singles), 1)
        self.assertEqual(len(pairs), 0)


class TestScoreGene(unittest.TestCase):
    def test_batch_passed_to_model_in_variant_order(self):
        endpoint = MutatedSequence.from_string(REFERENCE, "0AC2GT|0.9")

        class SumModel:
            """Prediction = number of positions differing from the reference."""

            def predict(self, batch, **_):
                reference = epistasis.one_hot_encode(REFERENCE)
                return (batch != reference).any(axis=2).sum(axis=1)[:, np.newaxis].astype(float)

        singles, pairs = epistasis.score_gene(SumModel(), "gene_1", endpoint)
        self.assertEqual(singles["reference_prediction"].iloc[0], 0.0)
        self.assertEqual(singles["single_prediction"].tolist(), [1.0, 1.0])
        self.assertEqual(pairs["pair_prediction"].tolist(), [2.0])
        self.assertEqual(singles["endpoint_prediction"].iloc[0], 2.0)


if __name__ == "__main__":
    unittest.main()
