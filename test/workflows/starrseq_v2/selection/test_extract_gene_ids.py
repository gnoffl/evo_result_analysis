"""Tests for extracting the measured gene ids of our STARR-seq v2 entries."""
import unittest

import pandas as pd

from workflows.starrseq_v2.selection.extract_gene_ids import measured_genes


class TestMeasuredGenes(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = pd.DataFrame({
            "identifier": ["a1", "a2", "b1", "c1", "d1"],
            "gene_id": ["AT1G2", "AT1G2", "NT1", "AT1G1", "AT1G3"],
            "species": ["arabidopsis", "arabidopsis", "ntab", "arabidopsis", "arabidopsis"],
        })
        # c1 is kept only as a duplicate of another contributor's row x9; d1 was dropped
        self.kept = pd.DataFrame({
            "id": ["a1", "a2", "b1", "x9", "c1"],
            "representative_id": ["a1", "a1", "b1", "x9", "x9"],
        })

    def test_keeps_genes_with_any_kept_row(self) -> None:
        genes = measured_genes(self.metadata, self.kept)
        self.assertEqual(genes.to_dict("list"), {
            "species": ["arabidopsis", "arabidopsis", "ntab"],
            "gene_id": ["AT1G1", "AT1G2", "NT1"],
        })


if __name__ == "__main__":
    unittest.main()
