import unittest

from Bio.Seq import Seq

from workflows.hoffie.zm00001eb002590_identity.map_cdnas import exact_blocks, splice_sites

EXON_1 = "ACGTTGCAAGCTTGGCATCGATCGA"  # 25 nt
EXON_2 = "TTGACCGGTAGCTAGGCTAACCGTA"  # 25 nt
INTRON = "GTAAAAAAAAAAAAAAAG"         # 18 nt, GT...AG
REGION = "CCCCC" + EXON_1 + INTRON + EXON_2 + "CCCCC"


class TestExactBlocks(unittest.TestCase):
    def test_plus_strand_spliced(self) -> None:
        blocks = exact_blocks(EXON_1 + EXON_2, REGION, offset=1, seed=10)
        self.assertEqual(blocks, [(1, 25, 6, 30, "+"), (26, 50, 49, 73, "+")])
        self.assertEqual(splice_sites(REGION, 1, blocks), ["gap 18 bp, placements: GT...AG"])

    def test_minus_strand_spliced(self) -> None:
        minus_region = str(Seq(REGION).reverse_complement())
        blocks = exact_blocks(EXON_1 + EXON_2, minus_region, offset=1, seed=10)
        # on the reverse-complemented region the exons sit at mirrored genome positions
        self.assertEqual(blocks, [(1, 25, 49, 73, "-"), (26, 50, 6, 30, "-")])
        self.assertEqual(splice_sites(minus_region, 1, blocks), ["gap 18 bp, placements: GT...AG"])

    def test_ambiguous_junction_lists_all_placements(self) -> None:
        # exon 1 ends in "AG" and the intron ends in "AG": the junction can move up to two bases left
        exon_1, exon_2 = "ACGTTGCAAGCTTGGCATCGATCAG", "TTGACCGGTAGCTAGGCTAACCGTA"
        region = "CCCCC" + exon_1 + "GTAAAAAAAAAAAAAAAG" + exon_2 + "CCCCC"
        blocks = exact_blocks(exon_1 + exon_2, region, offset=1, seed=10)
        self.assertEqual(splice_sites(region, 1, blocks), ["gap 18 bp, placements: GT...AG, GG...AA, AG...AA"])


if __name__ == "__main__":
    unittest.main()
