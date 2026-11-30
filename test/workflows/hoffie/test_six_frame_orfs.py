import unittest

from workflows.hoffie.zm00001eb002590_identity.six_frame_orfs import frame_orfs, stop_count, to_genome


class TestFrameOrfs(unittest.TestCase):
    def test_finds_orf_in_frame(self) -> None:
        sequence = "C" + "ATG" + "GCT" * 3 + "TAA" + "CC"
        self.assertEqual(frame_orfs(sequence, 1, min_codons=2), [(1, 16, 4)])
        self.assertEqual(frame_orfs(sequence, 0, min_codons=1), [])

    def test_short_orf_filtered(self) -> None:
        self.assertEqual(frame_orfs("ATGGCTTAA", 0, min_codons=3), [])

    def test_open_orf_without_stop_not_reported(self) -> None:
        self.assertEqual(frame_orfs("ATGGCTGCTGCT", 0, min_codons=1), [])


class TestStopCount(unittest.TestCase):
    def test_counts_only_in_frame(self) -> None:
        self.assertEqual(stop_count("TAATAGTGA", 0), 3)
        self.assertEqual(stop_count("TAATAGTGA", 1), 0)


class TestToGenome(unittest.TestCase):
    def test_plus(self) -> None:
        self.assertEqual(to_genome(0, 9, "+", 100, 20), (100, 108))

    def test_minus_maps_from_locus_end(self) -> None:
        # first 9 nt of the reverse strand = last 9 genome positions of a 20 bp locus starting at 100
        self.assertEqual(to_genome(0, 9, "-", 100, 20), (111, 119))


if __name__ == "__main__":
    unittest.main()
