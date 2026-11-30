#!/usr/bin/env bash
# Download every external source used to identify Zm00001eb002580, with retrieval date and md5.
# Usage: bash download_sources.sh   (run from any directory)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/downloads"
API="$OUT/api"
mkdir -p "$OUT" "$API"
LOG="$OUT/retrieval_log.tsv"
printf "retrieved_utc\turl\tfile\tmd5\n" > "$LOG"

fetch() {  # fetch <url> <target file>
    curl -sSf -m 7200 --retry 5 --retry-delay 10 --retry-all-errors -A "Mozilla/5.0" -o "$2" "$1"
    printf "%s\t%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$1" "${2#"$OUT"/}" "$(md5sum "$2" | cut -d' ' -f1)" >> "$LOG"
}

# MaizeGDB: B73 v5 (Zm00001eb.1) annotation release files
MGDB=https://download.maizegdb.org/Zm-B73-REFERENCE-NAM-5.0
for f in \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001e.1_ab.1_xref_gene_IDs.txt.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.genemodel_locus.txt.gz \
    NAM_noncoding_transcripts_README.txt \
    Zm-B73-REFERENCE-NAM-5.0.README \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.nc.gff3.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.nc.protein.fa.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.protein.fa.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.interproscan.tsv.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1AED_QI.scores.gz \
    Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv.gz \
    Zm00001eb.1.fulldata.txt.gz; do
    fetch "$MGDB/$f" "$OUT/$f"
done

# MaizeGDB: B73 v4 (Zm00001d.2) annotation and locus names, for the history of the expa6 name
MGDB4=https://download.maizegdb.org/Zm-B73-REFERENCE-GRAMENE-4.0
for f in \
    Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.1.genemodel_locus.txt.gz \
    Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.2.gff3.gz \
    Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.2.full_gene_data.txt.gz \
    Zm-B73-REFERENCE-GRAMENE-4.0_Zm00001d.2.protein.fa.gz; do
    fetch "$MGDB4/$f" "$OUT/$f"
done

# MaizeGDB: B73 gene-model cross references between assembly versions
for f in B73v3_to_B73v5.tsv B73v4_to_B73v5.tsv B73v5_to_B73v4.tsv B73v5_to_B73v3.tsv; do
    fetch "https://download.maizegdb.org/Pan-genes/B73_gene_xref/$f" "$OUT/$f"
done

# UniProtKB Swiss-Prot (reviewed entries only) as the local search database
fetch https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz \
    "$OUT/uniprot_sprot.fasta.gz"
fetch https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/reldate.txt \
    "$OUT/uniprot_reldate.txt"

# Larger search pools for the six-frame search: all Poaceae UniProtKB entries and Viridiplantae UniRef50
fetch "https://rest.uniprot.org/uniprotkb/stream?query=taxonomy_id:4479&format=fasta&compressed=true" \
    "$OUT/uniprotkb_poaceae.fasta.gz"
fetch "https://rest.uniprot.org/uniref/stream?query=taxonomy_id:33090+AND+identity:0.5&format=fasta&compressed=true" \
    "$OUT/uniref50_viridiplantae.fasta.gz"

# Database records for the locus (raw JSON/XML, unmodified)
ENS=https://rest.ensembl.org
for id in Zm00001eb002580 Zm00001eb002590; do
    fetch "$ENS/lookup/id/$id?content-type=application/json;expand=1" "$API/ensembl_lookup_$id.json"
    fetch "$ENS/xrefs/id/$id?content-type=application/json;all_levels=1" "$API/ensembl_xrefs_$id.json"
done
fetch "$ENS/overlap/region/zea_mays/1:7296000-7303000?feature=gene;content-type=application/json" \
    "$API/ensembl_overlap_genes_chr1_7296000-7303000.json"
fetch "$ENS/info/eg_version?content-type=application/json" "$API/ensembl_eg_version.json"

EUTILS=https://eutils.ncbi.nlm.nih.gov/entrez/eutils
fetch "$EUTILS/efetch.fcgi?db=gene&id=103631665&retmode=xml" "$API/ncbi_gene_103631665.xml"
fetch "$EUTILS/efetch.fcgi?db=nuccore&id=NM_001301757.1,BT087507&rettype=gb&retmode=text" \
    "$API/ncbi_nuccore_NM_001301757_BT087507.gb"
fetch "$EUTILS/efetch.fcgi?db=nuccore&id=BT085933,BT087507&rettype=gb&retmode=text" \
    "$API/ncbi_nuccore_BT085933_BT087507.gb"
fetch "$EUTILS/efetch.fcgi?db=nuccore&id=BT085933,BT087507&rettype=fasta&retmode=text" \
    "$API/ncbi_nuccore_BT085933_BT087507.fa"

for acc in C4J9L0 A0A804LD25 C4J536; do
    fetch "https://rest.uniprot.org/uniprotkb/$acc?format=json" "$API/uniprot_$acc.json"
done
