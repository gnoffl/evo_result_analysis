#!/usr/bin/env bash
#$ -N idx_002590
#$ -cwd
#$ -j y
#$ -pe smp 8
#$ -l h_vmem=4G
# Build a HISAT2 index (for RNA-seq) and a Bowtie index (for small RNA) of the whole genome.
# Usage: qsub 02_build_indices.sh <config.sh>
set -euo pipefail
source "$1"
export PATH="$ENV/bin:$PATH"
THREADS=${NSLOTS:-4}

mkdir -p "$WORK/index"
hisat2-build -p "$THREADS" "$GENOME" "$WORK/index/hisat2_genome"
bowtie-build --threads "$THREADS" "$GENOME" "$WORK/index/bowtie_genome"
