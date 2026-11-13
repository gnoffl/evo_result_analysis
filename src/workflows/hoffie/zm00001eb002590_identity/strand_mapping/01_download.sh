#!/usr/bin/env bash
# Download both runs from ENA and check them against ENA's md5 (retrieved 2026-11-13).
# Usage: bash 01_download.sh <config.sh>   (called by run_all.sh; needs internet; resumes partial downloads)
set -euo pipefail
source "$1"

mkdir -p "$WORK/fastq"
cd "$WORK/fastq"
ENA=ftp://ftp.sra.ebi.ac.uk/vol1/fastq/SRR423
wget -c "$ENA/009/SRR4237219/SRR4237219_1.fastq.gz"
wget -c "$ENA/009/SRR4237219/SRR4237219_2.fastq.gz"
wget -c "$ENA/007/SRR4237227/SRR4237227.fastq.gz"

cat > md5_ena.txt << EOF
1d51d7d111a2137ff478f3e05b1542a1  SRR4237219_1.fastq.gz
1ffcfee284c3bdeee71ce1b1701efc1a  SRR4237219_2.fastq.gz
a4e691a3fe2b9426a276ec4ed26cd2fa  SRR4237227.fastq.gz
EOF
md5sum -c md5_ena.txt
