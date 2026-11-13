#!/usr/bin/env bash
#$ -N strand_002590
#$ -cwd
#$ -j y
#$ -pe smp 8
#$ -l h_vmem=6G
# Run all steps one after the other in a single cluster job. The step scripts' own #$ lines are ignored here.
# Usage, from strand_mapping/:  mkdir -p data && cd data && qsub ../run_all.sh ../config.sh
set -euo pipefail
source "$1"

for step in 01_download 02_build_indices 03_map_rnaseq 04_map_srna 05_locus_tables; do
    echo "$(date) starting $step"
    bash "$SCRIPTS/$step.sh" "$1"  # if a step fails, set -e ends the job here
done
echo "$(date) all steps finished"
