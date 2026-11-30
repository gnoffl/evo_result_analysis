"""Write the gene ids of our own STARR-seq v2 entries that survived QA, one file per species."""
import os

import pandas as pd

OUTPUT = os.path.join(os.path.dirname(__file__), "output")
METADATA = os.path.join(OUTPUT, "full_meta_data_gernot.csv")
KEPT = os.path.join(os.path.dirname(__file__), "..", "qa", "output", "metadata_kept.csv")


def measured_genes(metadata: pd.DataFrame, kept: pd.DataFrame) -> pd.DataFrame:
    """Unique `species, gene_id` rows of the entries that survived QA, i.e. whose `identifier` is in `kept`.

    Duplicates count: they are measured through their representative's oligo.

    Args:
        metadata: `build_library` output with `identifier`, `gene_id`, `species`.
        kept: `check_upload_sheets` kept table with `id`.
    """
    genes = metadata.loc[metadata["identifier"].isin(kept["id"]), ["species", "gene_id"]]
    return genes.drop_duplicates().sort_values(["species", "gene_id"]).reset_index(drop=True)


def main() -> None:
    """Write one `output/measured_gene_ids_gernot_<species>.csv` per species and print its gene count."""
    genes = measured_genes(pd.read_csv(METADATA), pd.read_csv(KEPT))
    for species, species_genes in genes.groupby("species"):
        species_genes[["gene_id"]].to_csv(os.path.join(OUTPUT, f"measured_gene_ids_gernot_{species}.csv"), index=False)
        print(species, len(species_genes))


if __name__ == "__main__":
    main()
