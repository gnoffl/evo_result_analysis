#!/usr/bin/env bash
#$ -N locus_002590
#$ -cwd
#$ -j y
#$ -pe smp 1
#$ -l h_vmem=4G
# Extract the 002580/002590 window from both BAMs into small tables (and small BAMs for IGV) under $WORK/locus.
# All the logic is in locus_tables.py; this only passes on the settings from config.sh. Takes a few minutes.
# Usage: qsub 05_locus_tables.sh <config.sh>   (or bash 05_locus_tables.sh <config.sh>)
set -euo pipefail
source "$1"
export PATH="$ENV/bin:$PATH"

python "$SCRIPTS/locus_tables.py" "$WORK" "$GTF" "$RNA_RUN" "$SRNA_RUN" "$WINDOW_CHROM" "$WINDOW_START" "$WINDOW_END"
