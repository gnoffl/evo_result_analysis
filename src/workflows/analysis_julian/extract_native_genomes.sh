#!/usr/bin/env bash
# Extract the gene-flank frame of every annotated gene of A. thaliana and Z. mays with Evolution's
# extract_sequences.py: the native compositions for supplementary figure S2, panel D.
# Frame as in the SSR runs: 1000 bp extragenic, 500 bp intragenic, 20 bp central N padding (3020 bp).
set -euo pipefail

DATA=/home/gernot/ARCitect/ARCs/genRE/assays/Gene_Data/dataset
OUT="$(dirname "$(realpath "$0")")/native_genomes"
mkdir -p "$OUT"

extract() {
    conda run -n deepCREshap python -m evolution.extract_sequences \
        --fasta_path "$1" --annotation_path "$2" --output_path "$3" \
        --extragenic 1000 --intragenic 500 --gene_name_attribute gene_id --feature_type gene --overwrite
}

extract "$DATA/genomes/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa" \
    "$DATA/annotations/Arabidopsis_thaliana.TAIR10.52.gtf" "$OUT/arabidopsis_all_genes.fa"
extract "$DATA/genomes/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa" \
    "$DATA/annotations/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf" "$OUT/zea_all_genes.fa"
