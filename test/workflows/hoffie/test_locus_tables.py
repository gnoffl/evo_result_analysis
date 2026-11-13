import gzip
import os
import tempfile
import unittest

from workflows.hoffie.zm00001eb002590_identity.strand_mapping.locus_tables import (feature_intervals, read1_rna_strand,
                                                                                    read_length_counts, srna_row,
                                                                                    strand_check_counts, tag_value,
                                                                                    window_gtf_lines, write_bed)

GTF_LINES = [
    '1\tsrc\texon\t100\t200\t.\t+\t.\tgene_id "geneA"; transcript_id "geneA_T001";\n',
    '1\tsrc\texon\t150\t250\t.\t+\t.\tgene_id "geneA"; transcript_id "geneA_T002";\n',
    '1\tsrc\texon\t251\t300\t.\t+\t.\tgene_id "geneA"; transcript_id "geneA_T002";\n',
    '1\tsrc\texon\t400\t500\t.\t+\t.\tgene_id "geneA"; transcript_id "geneA_T001";\n',
    '1\tsrc\tCDS\t120\t180\t.\t+\t0\tgene_id "geneA"; transcript_id "geneA_T001";\n',
    '1\tsrc\texon\t100\t200\t.\t-\t.\tgene_id "geneB"; transcript_id "geneB_T001";\n',
]


def sam_fields(flag: int, position: int, cigar: str, sequence: str, tags: list) -> list:
    """Minimal SAM line split into columns."""
    return ["read", str(flag), "1", str(position), "60", cigar, "=", "0", "0", sequence, "*", *tags]


class TestTagValue(unittest.TestCase):
    def test_found_and_missing(self) -> None:
        fields = sam_fields(0, 1, "20M", "A" * 20, ["NM:i:0", "XS:A:-", "XM:i:12"])
        self.assertEqual(tag_value(fields, "XS"), "-")
        self.assertEqual(tag_value(fields, "XM"), "12")
        self.assertIsNone(tag_value(fields, "NH"))


class TestWindowGtfLines(unittest.TestCase):
    def test_keeps_overlapping_features_only(self) -> None:
        lines = ["#comment\n",
                 "1\tsrc\texon\t10\t20\t.\t+\t.\tx\n",    # ends at window start: overlaps
                 "1\tsrc\texon\t5\t9\t.\t+\t.\tx\n",      # before the window
                 "2\tsrc\texon\t25\t30\t.\t+\t.\tx\n",    # other chromosome
                 "1\tsrc\texon\t40\t50\t.\t+\t.\tx\n"]    # starts at window end: overlaps
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test.gtf")
            with open(path, "w") as handle:
                handle.writelines(lines)
            kept = window_gtf_lines(path, "1", 20, 40)
        self.assertEqual(kept, [lines[1], lines[4]])


class TestFeatureIntervals(unittest.TestCase):
    def test_merges_overlapping_and_touching_exons_of_one_gene(self) -> None:
        self.assertEqual(feature_intervals(GTF_LINES, "exon", "geneA"), [(100, 300), (400, 500)])

    def test_feature_type_and_gene_are_respected(self) -> None:
        self.assertEqual(feature_intervals(GTF_LINES, "CDS", "geneA"), [(120, 180)])
        self.assertEqual(feature_intervals(GTF_LINES, "exon", "geneB"), [(100, 200)])


class TestWriteBed(unittest.TestCase):
    def test_converts_to_zero_based_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test.bed")
            write_bed(path, "1", [(100, 300)])
            with open(path) as handle:
                self.assertEqual(handle.read(), "1\t99\t300\n")


class TestDutpRule(unittest.TestCase):
    def test_read1_strand_is_swapped(self) -> None:
        self.assertEqual(read1_rna_strand(64), "-")        # read 1 on the plus strand: RNA from minus
        self.assertEqual(read1_rna_strand(64 + 16), "+")   # read 1 on the minus strand: RNA from plus

    def test_strand_check_counts_spliced_reads_only(self) -> None:
        records = [sam_fields(64 + 16, 1, "50M100N100M", "A", ["XS:A:+"]),
                   sam_fields(64 + 16, 1, "50M100N100M", "A", ["XS:A:+"]),
                   sam_fields(64, 1, "50M100N100M", "A", ["XS:A:+"]),
                   sam_fields(64, 1, "50M100N100M", "A", []),
                   sam_fields(64, 1, "150M", "A", ["XS:A:-"])]   # not spliced: ignored
        counts = strand_check_counts(iter(records))
        self.assertEqual(counts, {("+", "+"): 2, ("+", "-"): 1, ("none", "-"): 1})


class TestSrnaRow(unittest.TestCase):
    def test_plus_and_minus(self) -> None:
        self.assertEqual(srna_row(sam_fields(0, 1000, "21M", "A" * 21, ["XM:i:1"])),
                         (1000, 1020, "+", 21, "1", "A" * 21))
        self.assertEqual(srna_row(sam_fields(16, 1000, "24M", "C" * 24, [])),
                         (1000, 1023, "-", 24, "NA", "C" * 24))


class TestReadLengthCounts(unittest.TestCase):
    def test_counts_sequence_lines_only(self) -> None:
        records = "@r1\nACGTACGTACGTACGTACGTA\n+\nIIIIIIIIIIIIIIIIIIIII\n@r2\nACGT\n+\nIIII\n@r3\nTTTT\n+\nIIII\n"
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "reads.fastq.gz")
            with gzip.open(path, "wt") as handle:
                handle.write(records)
            self.assertEqual(read_length_counts(path), {21: 1, 4: 2})


if __name__ == "__main__":
    unittest.main()
