import os
import tempfile
import unittest

import pandas as pd

from workflows.hoffie.zm00001eb002590_identity.strand_mapping.plot_locus import (load_gene_models, plot_rnaseq_zoom,
                                                                                  srna_coverage, srna_length_counts)


def srna_table(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=pd.Index(["start", "end", "strand", "length"]))


class TestLoadGeneModels(unittest.TestCase):
    def test_keeps_exon_and_cds_with_transcript_id(self) -> None:
        lines = [
            '1\tsrc\tgene\t10\t50\t.\t+\t.\tgene_id "g1";',
            '1\tsrc\texon\t10\t20\t.\t+\t.\tgene_id "g1"; transcript_id "g1_T001";',
            '1\tsrc\tCDS\t12\t20\t.\t+\t0\tgene_id "g1"; transcript_id "g1_T001";',
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "window.gtf")
            with open(path, "w") as handle:
                handle.write("\n".join(lines) + "\n")
            models = load_gene_models(path)
        self.assertEqual(models["feature"].tolist(), ["exon", "CDS"])
        self.assertEqual(models["transcript_id"].tolist(), ["g1_T001", "g1_T001"])
        self.assertEqual(models["start"].tolist(), [10, 12])


class TestSrnaCoverage(unittest.TestCase):
    def test_counts_per_strand_and_inclusive_ends(self) -> None:
        coverage = srna_coverage(srna_table([(3, 5, "+", 3), (4, 4, "-", 1), (4, 6, "+", 3)]), 1, 6)
        self.assertEqual(coverage["+"].tolist(), [0, 0, 1, 2, 2, 1])
        self.assertEqual(coverage["-"].tolist(), [0, 0, 0, 1, 0, 0])

    def test_reads_clipped_to_window(self) -> None:
        coverage = srna_coverage(srna_table([(0, 2, "-", 3), (5, 9, "+", 5)]), 1, 6)
        self.assertEqual(coverage["-"].tolist(), [1, 1, 0, 0, 0, 0])
        self.assertEqual(coverage["+"].tolist(), [0, 0, 0, 0, 1, 1])


class TestSrnaLengthCounts(unittest.TestCase):
    def test_missing_strand_filled_with_zero(self) -> None:
        counts = srna_length_counts(srna_table([(1, 21, "+", 21), (1, 21, "+", 21), (1, 24, "+", 24)]))
        self.assertEqual(counts.loc[21, "+"], 2)
        self.assertEqual(counts.loc[24, "-"], 0)
        self.assertEqual(counts.columns.tolist(), ["+", "-"])


class TestPlotRnaseqZoom(unittest.TestCase):
    def test_writes_figure(self) -> None:
        gtf_line = '1\tsrc\texon\t10\t20\t.\t+\t.\tgene_id "g1"; transcript_id "g1_T001";'
        depth = pd.DataFrame({"position": range(1, 31), "depth_from_plus": 1, "depth_from_minus": 2})
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "window.gtf"), "w") as handle:
                handle.write(gtf_line + "\n")
            depth.to_csv(os.path.join(directory, "rnaseq_depth.tsv"), sep="\t", index=False)
            output_path = os.path.join(directory, "zoom.png")
            plot_rnaseq_zoom(directory, output_path, 5, 25)
            self.assertTrue(os.path.getsize(output_path) > 0)


if __name__ == "__main__":
    unittest.main()
