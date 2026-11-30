#!/usr/bin/env bash
# DIAMOND blastx (all six frames) of the unspliced locus chr1:7298847-7301595 against Swiss-Prot,
# all Poaceae UniProtKB entries and Viridiplantae UniRef50.
# Requires download_sources.sh and six_frame_orfs.py (writes results/six_frame_locus.fa) to have run first.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DIAMOND=/home/gernot/miniconda3/envs/deepcre_tools/bin/diamond
QUERY="$HERE/results/six_frame_locus.fa"

for db in uniprot_sprot uniprotkb_poaceae uniref50_viridiplantae; do
    [ -f "$HERE/downloads/$db.dmnd" ] || \
        "$DIAMOND" makedb --in "$HERE/downloads/$db.fasta.gz" --db "$HERE/downloads/$db" --quiet
    # all targets and all HSPs, so weak hits in other frames are not crowded out by the many expansin hits
    # (--range-culling would do this more cheaply but requires frameshift mode -F)
    "$DIAMOND" blastx --ultra-sensitive --quiet --max-target-seqs 0 --max-hsps 0 --evalue 10 \
        --query "$QUERY" --db "$HERE/downloads/$db" \
        --outfmt 6 qseqid sseqid pident length qframe qstart qend sstart send slen evalue bitscore stitle \
        --out "$HERE/results/blastx_${db}.tsv"
done

# Are the minus-strand hits themselves antisense to an expansin? blastx of their CDS (from download_hit_cds.sh):
# a Swiss-Prot hit in a negative frame means the CDS reads an expansin in reverse.
if [ -d "$HERE/downloads/hit_cds" ]; then
    for cds in "$HERE"/downloads/hit_cds/*.fa; do  # rename each record to its UniProt accession
        printf ">%s\n" "$(basename "$cds" .fa)"; tail -n +2 "$cds"
    done > "$HERE/results/hit_cds.fa"
    "$DIAMOND" blastx --ultra-sensitive --quiet --max-target-seqs 3 --evalue 1e-3 \
        --query "$HERE/results/hit_cds.fa" --db "$HERE/downloads/uniprot_sprot" \
        --outfmt 6 qseqid pident length qframe qstart qend evalue stitle \
        --out "$HERE/results/blastx_hit_cds_sprot.tsv"
fi
