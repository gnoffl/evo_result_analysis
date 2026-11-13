#!/usr/bin/env bash
#$ -N srna_002590
#$ -cwd
#$ -j y
#$ -pe smp 8
#$ -l h_vmem=2G
# Map small RNA reads to the genome (Bowtie, no introns), sort and index the BAM.
# Reads are already adapter-trimmed by the submitter (18-30 nt), so there is no trimming step.
# Usage: qsub 04_map_srna.sh <config.sh>
set -euo pipefail
source "$1"
export PATH="$ENV/bin:$PATH"
THREADS=${NSLOTS:-4}
OUT="$WORK/srna"
mkdir -p "$OUT"

# -v 1: at most 1 mismatch; -a --best --strata: report all alignments with the fewest mismatches;
# -m 50: drop reads that align to more than 50 places; --no-unal: keep only aligned reads
bowtie -p "$THREADS" -v 1 -a --best --strata -m 50 --no-unal -S -x "$WORK/index/bowtie_genome" \
    "$WORK/fastq/$SRNA_RUN.fastq.gz" 2> "$OUT/bowtie_summary.txt" \
    | samtools sort -@ "$THREADS" -o "$OUT/$SRNA_RUN.bam" -
samtools index "$OUT/$SRNA_RUN.bam"
