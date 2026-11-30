"""Unit tests for ``workflows.analysis_julian.ssr_composition``."""

import json
import os
import tempfile
import unittest

import numpy as np

from workflows.analysis_julian.ssr_composition import (
    WINDOW_SIZE, base_counts, gc, jsd, jsd_before_after, jsd_null, load_native_sequences, load_sequences, one_hot,
    profile_from_counts,
)


def random_sequences(alphabet: str, count: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list(alphabet), 40)) for _ in range(count)]


class TestLoadSequences(unittest.TestCase):
    def test_picks_max_fitness_entry_keyed_by_gene_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "summary.json")
            with open(path, "w") as f:
                json.dump({"1_AT1G01720_gene:1-4_260211_114152_430631": {
                    "reference_sequence": "AAGT", "4999": ["|0.1", "0AG|0.5", "0AG2GC|0.9"]}}, f)
            selected = load_sequences(path)
        self.assertEqual(list(selected), ["1_AT1G01720"])
        self.assertEqual(selected["1_AT1G01720"].mutated_sequence, "GACT")


class TestSequenceHelpers(unittest.TestCase):
    def test_gc_ignores_n(self):
        self.assertEqual(gc("GCAT"), 0.5)
        self.assertEqual(gc("GGNN"), 1.0)

    def test_one_hot_shape_and_n_rows(self):
        encoded = one_hot(["ACGN", "TTTT"])
        self.assertEqual(encoded.shape, (2, 4, 4))
        np.testing.assert_array_equal(encoded[0, 3], [0, 0, 0, 0])
        np.testing.assert_array_equal(encoded[0, 1], [0, 1, 0, 0])

    def test_profile_from_counts_window_frequencies(self):
        counts = np.zeros((WINDOW_SIZE + 1, 4))
        counts[:, 0] = 1
        counts[-1] = [0, 1, 0, 0]
        profile = profile_from_counts(counts)
        self.assertEqual(profile.shape, (2, 4))
        np.testing.assert_allclose(profile[0], [1, 0, 0, 0])
        np.testing.assert_allclose(profile[1], [(WINDOW_SIZE - 1) / WINDOW_SIZE, 1 / WINDOW_SIZE, 0, 0])

    def test_jsd_is_mean_over_windows_in_bits(self):
        p = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0]])
        q = np.array([[0, 1.0, 0, 0], [0.5, 0.5, 0, 0]])
        self.assertAlmostEqual(jsd(p, p), 0.0)
        self.assertAlmostEqual(jsd(p, q), 0.5)  # windows: 1 bit and 0 bits


class TestJsdBeforeAfter(unittest.TestCase):
    def setUp(self):
        self.before = one_hot(random_sequences("AATC", 6, seed=1))
        self.native = profile_from_counts(one_hot(random_sequences("GGCA", 6, seed=2)).sum(axis=0))

    def test_unchanged_genes_have_zero_delta(self):
        result = jsd_before_after(self.before, self.before.copy(), self.native, 50, np.random.default_rng(0))
        self.assertEqual(result["delta"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(result["before"][0], result["after"][0])

    def test_values_and_ci_ordering(self):
        after = one_hot(random_sequences("GGCA", 6, seed=3))
        result = jsd_before_after(self.before, after, self.native, 200, np.random.default_rng(0))
        expected_before = jsd(profile_from_counts(self.before.sum(axis=0)), self.native)
        self.assertAlmostEqual(result["before"][0], expected_before)
        self.assertLess(result["delta"][0], 0)  # "after" is drawn from the native alphabet
        for value, low, high in result.values():
            self.assertLessEqual(low, high)


def as_codes(sequences: list) -> np.ndarray:
    return np.array([list(sequence.encode()) for sequence in sequences], dtype=np.uint8)


class TestNativeSequences(unittest.TestCase):
    def test_load_native_sequences_reads_one_row_per_sequence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "genes.fa")
            with open(path, "w") as f:
                f.write(">1_AT1G01720_gene:0-4\nACGT\n>2_AT2G00001_gene:4-0\nTTNA\n")
            loaded = load_native_sequences(path)
        np.testing.assert_array_equal(loaded, as_codes(["ACGT", "TTNA"]))

    def test_base_counts_matches_summed_one_hot(self):
        sequences = random_sequences("ACGTN", 5, seed=5)
        np.testing.assert_array_equal(base_counts(as_codes(sequences)), one_hot(sequences).sum(axis=0))


class TestJsdNull(unittest.TestCase):
    def test_identical_genes_give_zero_and_mixed_genes_positive(self):
        identical = as_codes(["ACGT" * 10] * 4)
        identical_profile = profile_from_counts(base_counts(identical))
        self.assertAlmostEqual(jsd_null(identical, identical_profile, 2, 10, np.random.default_rng(0)), 0.0)
        mixed = as_codes(random_sequences("ACGT", 6, seed=4))
        mixed_profile = profile_from_counts(base_counts(mixed))
        self.assertGreater(jsd_null(mixed, mixed_profile, 3, 10, np.random.default_rng(0)), 0.0)

    def test_drawing_all_genes_gives_zero(self):
        native = as_codes(random_sequences("ACGT", 6, seed=6))
        native_profile = profile_from_counts(base_counts(native))
        self.assertAlmostEqual(jsd_null(native, native_profile, 6, 5, np.random.default_rng(0)), 0.0)


if __name__ == "__main__":
    unittest.main()
