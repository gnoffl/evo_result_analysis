#!/usr/bin/env bash
# Collect every annotation record on Zm00001eb002590 / Zm00001eb002580 / the expansin into results/annotation_records.txt.
# Requires download_sources.sh to have run first.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DL="$HERE/downloads"
ANN=/home/gernot/ARCitect/ARCs/genRE/assays/Gene_Data/dataset/annotations
RNA=/home/gernot/ARCitect/ARCs/genRE/assays/Gene_Data/dataset/RNA_seq
IDS="Zm00001eb002590|Zm00001eb002580|Zm00001d027520|GRMZM2G095968"
mkdir -p "$HERE/results"

section() { printf "\n=== %s\n" "$1"; }
{
section "Ensembl Plants 52 GTF (file used for the Hoffie extraction): genes on chr1 7296000-7303000"
awk -F'\t' '$1=="1" && $3=="gene" && $4<7303000 && $5>7296000' "$ANN/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf"
section "Ensembl Plants 52 GTF: all Zm00001eb002590 features"
grep 'gene_id "Zm00001eb002590"' "$ANN/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf" | cut -f1,3,4,5,7

section "NCBI RefSeq GCF_902167145.1: genes and CDS on NC_050096.1 7296000-7303000"
awk -F'\t' '$1=="NC_050096.1" && ($3=="gene"||$3=="CDS") && $4<7303000 && $5>7296000' \
    "$ANN/GCF_902167145.1_Zm-B73-REFERENCE-NAM-5.0_genomic.gff" | cut -f3,4,5,7,9 | cut -c1-220

section "AGPv3 (release 21) record of GRMZM2G095968"
grep -m1 "ID=GRMZM2G095968;" "$ANN/Zea_mays.AGPv3.21.gff3" || true

section "MaizeGDB v5 gene models (coding and non-coding GFF3)"
zcat "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3.gz" "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.nc.gff3.gz" \
    | grep -E "ID=($IDS)[;_]" | cut -f1,3,4,5,7,9 | cut -c1-200

section "MaizeGDB v5 locus names (genemodel_locus)"
zcat "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.genemodel_locus.txt.gz" | grep -E "$IDS" || echo "(none)"
section "MaizeGDB v4 locus names (genemodel_locus)"
zcat "$DL/Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.1.genemodel_locus.txt.gz" | grep -E "$IDS" | sort -u
section "MaizeGDB v4 gene model Zm00001d027520 (gene + CDS)"
zcat "$DL/Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.2.gff3.gz" \
    | awk -F'\t' '$9~/Zm00001d027520/ && ($3=="gene"||$3=="CDS")' | cut -f1,3,4,5,7

section "MaizeGDB v5 full gene data"
zcat "$DL/Zm00001eb.1.fulldata.txt.gz" | grep -E "$IDS"
section "MaizeGDB cross-version xrefs (B73v3/v4 <-> v5)"
grep -H -E "$IDS" "$DL"/B73v*_to_B73v*.tsv | cut -c1-200
section "MaizeGDB Zm00001e.1 -> Zm00001eb.1 xref"
zcat "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001e.1_ab.1_xref_gene_IDs.txt.gz" | grep -E "$IDS"

section "MaizeGDB MAKER evidence scores (eAED; QI)"
zcat "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1AED_QI.scores.gz" | grep -E "$IDS" || echo "(none)"
section "MaizeGDB InterProScan hits"
zcat "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.interproscan.tsv.gz" | grep -E "$IDS" | cut -f1,4,5,6,12,13 || echo "(none)"
section "MaizeGDB EnTAP functional annotation"
zcat "$DL/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv.gz" | grep -E "$IDS" | cut -f1-14 || echo "(none)"

section "Ensembl REST (current release): biotype and logic_name"
for id in Zm00001eb002590 Zm00001eb002580; do
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2], d['biotype'], d['logic_name'], d['strand'])" \
        "$DL/api/ensembl_lookup_$id.json" "$id"
done
cat "$DL/api/ensembl_eg_version.json"; echo

section "Local RNA-seq tables (genRE ARC): rows for the locus"
grep -H -E "$IDS" "$RNA"/zea_*.csv | cut -c1-300 || echo "(none)"
} > "$HERE/results/annotation_records.txt"
