#!/usr/bin/env bash
#$ -N rna_002590
#$ -cwd
#$ -j y
#$ -pe smp 8
#$ -l h_vmem=6G
# Trim adapters (fastp), map read pairs to the genome (HISAT2), sort and index the BAM.
# Usage: qsub 03_map_rnaseq.sh <config.sh>
set -euo pipefail
source "$1"
export PATH="$ENV/bin:$PATH"
THREADS=${NSLOTS:-4}
OUT="$WORK/rnaseq"
mkdir -p "$OUT"

fastp -i "$WORK/fastq/${RNA_RUN}_1.fastq.gz" -I "$WORK/fastq/${RNA_RUN}_2.fastq.gz" \
    -o "$OUT/trimmed_1.fastq.gz" -O "$OUT/trimmed_2.fastq.gz" \
    --detect_adapter_for_pe -w "$THREADS" -h "$OUT/fastp.html" -j "$OUT/fastp.json"

hisat2 -p "$THREADS" --no-unal -x "$WORK/index/hisat2_genome" \
    -1 "$OUT/trimmed_1.fastq.gz" -2 "$OUT/trimmed_2.fastq.gz" --summary-file "$OUT/hisat2_summary.txt" \
    | samtools sort -@ "$THREADS" -m 1G -o "$OUT/$RNA_RUN.bam" -
samtools index "$OUT/$RNA_RUN.bam"
