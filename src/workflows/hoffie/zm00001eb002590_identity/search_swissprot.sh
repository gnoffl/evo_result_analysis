#!/usr/bin/env bash
# Local DIAMOND blastp of the candidate proteins (results/proteins.fa) against UniProtKB/Swiss-Prot.
# Requires download_sources.sh and characterize_locus.py to have run first.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DIAMOND=/home/gernot/miniconda3/envs/deepcre_tools/bin/diamond

"$DIAMOND" version > "$HERE/results/diamond_version.txt"
"$DIAMOND" makedb --in "$HERE/downloads/uniprot_sprot.fasta.gz" --db "$HERE/downloads/uniprot_sprot" --quiet
"$DIAMOND" blastp --ultra-sensitive --quiet \
    --query "$HERE/results/proteins.fa" --db "$HERE/downloads/uniprot_sprot" \
    --evalue 10 --max-target-seqs 10 \
    --outfmt 6 qseqid sseqid pident length qstart qend qlen sstart send slen evalue bitscore stitle \
    --out "$HERE/results/diamond_swissprot.tsv"
