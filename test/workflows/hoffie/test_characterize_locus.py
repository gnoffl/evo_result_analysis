import gzip
import os
import tempfile
import unittest

from workflows.hoffie.zm00001eb002590_identity.characterize_locus import locate_blocks, overlap_bp, read_fasta, splice


class TestSplice(unittest.TestCase):
    def test_plus_strand_joins_exons_in_genome_order(self) -> None:
        # positions 1..10 = ACGTACGTAC
        self.assertEqual(splice("ACGTACGTAC", [(5, 6), (1, 2)], "+"), "ACAC")

    def test_minus_strand_is_reverse_complement(self) -> None:
        self.assertEqual(splice("AACCGGTTAA", [(1, 4)], "-"), "GGTT")

    def test_offset_shifts_coordinates(self) -> None:
        self.assertEqual(splice("ACGT", [(101, 102)], "+", offset=100), "CG")


class TestOverlap(unittest.TestCase):
    def test_partial_and_disjoint(self) -> None:
        self.assertEqual(overlap_bp([(1, 10)], [(5, 20), (30, 40)]), 6)

    def test_touching_single_base(self) -> None:
        self.assertEqual(overlap_bp([(1, 5)], [(5, 9)]), 1)


class TestLocateBlocks(unittest.TestCase):
    def test_finds_plus_and_minus_blocks(self) -> None:
        region = "TTTTACGGATTTTTCCCAAGTTTT"
        # block 1 "ACGGA" on plus at 0-based 4; block 2 "CTTGG" is the revcomp of "CCAAG" at 0-based 15
        located = locate_blocks(region, "ACGGANNNCTTGG", offset=100)
        self.assertEqual(located, [(104, 108, "+"), (115, 119, "-")])


class TestReadFasta(unittest.TestCase):
    def test_reads_gzipped_multiline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "x.fa.gz")
            with gzip.open(path, "wt") as handle:
                handle.write(">a desc\nAC\nGT\n>b\nTT\n")
            self.assertEqual(read_fasta(path), {"a": "ACGT", "b": "TT"})


if __name__ == "__main__":
    unittest.main()
