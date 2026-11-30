#!/usr/bin/env bash
# Download the CDS of the blastx hits from search_six_frame.sh that are not on the expansin's plus frames
# (minus-strand hits in UniRef50 and Poaceae UniProtKB with E <= 1e-3, plus the frame +1 hit A0A804RD91;
# excluding A0A804LD25 = Zm00001eb002590 itself and C4J536, its cDNA; A0A804PE03 shares gene Zm00001eb228420
# with A0A804U779, so only its UniProt record is fetched).
# Appends to downloads/retrieval_log.tsv. Usage: bash download_hit_cds.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/downloads"
LOG="$OUT/retrieval_log.tsv"

fetch() {  # fetch <url> <target file>
    curl -sSf -m 300 --retry 5 --retry-delay 10 --retry-all-errors -A "Mozilla/5.0" -o "$2" "$1"
    printf "%s\t%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$1" "${2#"$OUT"/}" "$(md5sum "$2" | cut -d' ' -f1)" >> "$LOG"
}

mkdir -p "$OUT/hit_cds"
# UniProt accession : CDS id (ENA protein_id, or Ensembl transcript for entries without an EMBL CDS)
for pair in F2DV36:BAJ98957.1 A0A0P0VSQ3:BAS82150.1 A0A0N7KMR9:BAS99585.1 B8A3T3:ACL54832.1 \
    C4J0G3:ACR34663.1 A0A0P0XWR1:BAT11877.1 A0AAU9SXF2:CAH2075796.1 C0HJ92:ACN27095.1; do
    fetch "https://www.ebi.ac.uk/ena/browser/api/fasta/${pair#*:}" "$OUT/hit_cds/${pair%%:*}.fa"
done
for pair in A0A8R7VE41:TuG1812S0000743500.01.T01 A0A804RD91:Zm00001eb402550_T002 A0A804U779:Zm00001eb228420_T002; do
    fetch "https://rest.ensembl.org/sequence/id/${pair#*:}?type=cds;content-type=text/x-fasta" "$OUT/hit_cds/${pair%%:*}.fa"
done
for accession in F2DV36 A0A0P0VSQ3 A0A0N7KMR9 B8A3T3 C4J0G3 A0A0P0XWR1 A0AAU9SXF2 C0HJ92 A0A8R7VE41 A0A804RD91 \
    A0A804U779 A0A804PE03; do
    fetch "https://rest.uniprot.org/uniprotkb/$accession?format=json" "$OUT/hit_cds/uniprot_$accession.json"
done
