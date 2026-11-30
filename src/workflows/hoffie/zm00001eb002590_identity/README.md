# What is Zm00001eb002590 (the Hoffie "ZmEXPA6" target)?

Started 2026-11-03. All coordinates: B73 Zm-B73-REFERENCE-NAM-5.0, chr1, 1-based inclusive.

## How to reproduce

From the repo root (package installed with `pip install -e .`):

```bash
D=src/workflows/hoffie/zm00001eb002590_identity
M=workflows.hoffie.zm00001eb002590_identity
bash $D/download_sources.sh      # external files + raw API records -> downloads/ (retrieval_log.tsv: date, URL, md5)
bash $D/inspect_annotations.sh   # every annotation record used below -> results/annotation_records.txt
conda run -n deepCREshap python -m $M.characterize_locus    # -> results/locus_summary.txt, results/proteins.fa
conda run -n deepCREshap python -m $M.paper_protein_match   # -> results/paper_protein_match.txt
conda run -n deepCREshap python -m $M.map_cdnas             # -> results/cdna_mapping.txt
bash $D/search_swissprot.sh      # -> results/diamond_swissprot.tsv
conda run -n deepCREshap python -m $M.six_frame_orfs        # -> results/six_frame_orfs.txt, results/six_frame_locus.fa
bash $D/download_hit_cds.sh      # CDS of the minus-strand blastx hits -> downloads/hit_cds/ (list taken from the next step)
bash $D/search_six_frame.sh      # -> results/blastx_{uniprot_sprot,uniprotkb_poaceae,uniref50_viridiplantae,hit_cds_sprot}.tsv
```

The UniProt stream endpoint can end early without an error (2026-11-04: the first Poaceae download held 124,000 of
2,401,239 entries). Check the entry counts against UniProt release 2026_03: Poaceae UniProtKB 2,401,239 and
Viridiplantae UniRef50 4,793,605 (`zcat FILE | grep -c '^>'`).

Local inputs: genome FASTA, Ensembl 52 GTF, RefSeq GFF and AGPv3 GFF3 from the genRE ARC
(`assays/Gene_Data/dataset/`), and the Hoffie run input `Evolution/data/collabs/hoffie/zea_goi_3.fa`.

## Where the 2026-10-30 statement came from

Session `27f6cdc5` (transcript in `~/.claude/projects/...evo-result-analysis/27f6cdc5-*.jsonl`), 2026-10-30
13:32-13:41 UTC, after the request "double check the ZmEXPA6 <-> Zm00001eb002590 identity":

1. Grepped the Ensembl 52 GTF and the RefSeq GFF at the locus: RefSeq has only `LOC103631665`
   "expansin-like A1" on the plus strand, nothing on the minus strand.
2. Translated both CDSs from the genome: 002590 gives 320 aa; RefSeq `NP_001288686.1` gives the 278 aa expansin.
3. A web search summary claimed MaizeGDB lists Zm00001eb002590 as `expa6` / "expansin-like6". The MaizeGDB
   page itself returned 403, so this was **not verified then**. It is verified now from MaizeGDB's download
   files (point 1 under "Findings").
4. Ensembl `Zm00001eb002580` exons matched the internal exon boundaries of `NM_001301757.1`.
5. Conclusion written to the journal: "the ZmEXPA6 label does not hold". **That is only half right.**
   The label is MaizeGDB's official locus name for 002590. What does not hold is that 002590 encodes the
   expansin.

## Findings

1. **Name history (MaizeGDB files).** `expa6` / "expansin-like6" is the MaizeGDB locus name of v4
   `Zm00001d027520`. That is a plus-strand, 4-exon gene whose protein is identical to the 278 aa expansin
   (`results/locus_summary.txt`). MaizeGDB's v4->v5 and v3->v5 xrefs map `Zm00001d027520` and
   `GRMZM2G095968` to **Zm00001eb002590**, and the v5 locus table attaches `expa6` to it. The v5 gene that
   actually carries the expansin exons, `Zm00001eb002580`, has no name and is classed `non_coding`
   (`cshl_noncoding_gene`). This is still true in current Ensembl Plants (release 63).
2. **Zm00001eb002590 is the expansin locus read on the opposite strand.** It is a single-exon minus-strand
   model, 7298972-7300989. Its CDS (7299446-7300408, 963 nt with stop, 320 aa) overlaps the expansin CDS
   by 488 bp on the other strand.
3. **No evidence that it is a real protein-coding gene.**
   - MAKER eAED = 1.00, i.e. no agreement with any evidence.
   - QI = `581|-1|0|1|-1|0|1|474|320`. Read with the QI field order from the MAKER mailing list: no EST
     overlap of the exon, single exon, 320 aa.
   - No InterProScan hit. No EnTAP hit. The only GO term is "integral component of membrane".
   - UniProt A0A804LD25 is "Predicted", with no domains.
   - DIAMOND `--ultra-sensitive` against Swiss-Prot: no hit at E <= 10.
   - The expansin protein, by contrast, hits rice EXLA1 at 80% identity.
4. **Probable origin: a reversed cDNA.** The only relative of the 002590 protein in UniRef50 is C4J536.
   C4J536 is translated from the full-length cDNA **BT085933** (Soderlund et al. 2009). That cDNA maps
   exactly (1265/1265 nt) onto the expansin exons in minus orientation (`results/cdna_mapping.txt`):
   - Its two gaps are the expansin introns 1 and 3, and it retains intron 2.
   - In its own orientation, no placement of either gap is GT...AG. Both allow CT...AC, which is the plus
     strand's GT...AG read backwards.
   - The expansin cDNA BT087507 maps in plus orientation, with GT...AG at all three introns.

   So BT085933 is most likely the expansin transcript deposited in reverse orientation. The 002590 ORF is
   its antisense ORF, without splicing: C4J536 is the same protein minus 49 aa, and 147 nt / 3 = 49 aa.
   This is inference, not proof.
5. **What the Hoffie window covers** (`results/locus_summary.txt`). Both 1500 bp blocks of the optimised
   input lie on the minus strand:
   - The TSS block, chr1:7300490-7301989, is the expansin's 3' end: 1106 bp overlap with the exons of
     Ensembl 002580_T001, 0 bp with its CDS.
   - The TTS block, chr1:7297972-7299471, contains the expansin TSS and 375 bp of its CDS.
   - So the region that was optimised as a "promoter" is downstream of the expansin, not its promoter.
6. **Sun et al. 2025 (Agronomy 15:2240, doi:10.3390/agronomy15092240) cloned the expansin, not the
   002590 ORF.** They report an 837 bp ORF and 278 aa protein, taken "from MaizeGDB". Their reported
   formula C1320H2079N391O386S14 is identical to that of `NP_001288686.1` = v4 `Zm00001d027520_P001`.
   002590 gives C1581H2563N513O415S8.
   - Their mass, 30,051.26 Da, is 0.33 Da off our 30,050.93 Da. This is attributed to atomic-mass
     constants, which was not checked.
   - Their closest homolog, "Sorghum bicolor expansin-like A1", agrees.
   - Their text calls it an α-expansin, but the Swiss-Prot hits place it in expansin-like A (EXLA).

7. **Six frames of the locus** (chr1:7298847-7301595, 2749 bp, union of 002580 and 002590; `results/six_frame_orfs.txt`).
   - Stop codons per frame: plus strand 29 / 30 / 36, minus strand 28 / 23 / 25.
   - ATG..stop ORFs of at least 100 codons: 7299269-7299580 (+, 103 aa), 7299217-7299558 (-, 113 aa), and
     7299446-7300408 (-, 320 aa) = 002590. The expansin itself is spliced, so it shows up only as hits, not as
     one ORF.
8. **blastx of the unspliced locus in all six frames** (DIAMOND `--ultra-sensitive`, E <= 10, all targets and HSPs).
   Searched against UniProt 2026_03: Swiss-Prot, all Poaceae UniProtKB entries (2.4 M), and Viridiplantae
   UniRef50 (4.8 M clusters).
   - Plus frames +2 / +3 hold almost all hits (several thousand at E <= 1e-3): expansins, best rice EXLA1.
   - Swiss-Prot has nothing on the minus strand except mouse polyserase-2 at E = 0.6, so no reviewed
     protein resembles any minus-strand frame.
   - On the minus strand, Poaceae and UniRef50 give 002590 itself (A0A804LD25, frame -3) and C4J536 (its
     reversed cDNA, point 4). They also give 10 unreviewed proteins with E <= 1e-3:
     - barley F2DV36 (47% over 203 aa, E = 3e-32);
     - rice Os03g0132250, Os06g0725350, Os10g0542550;
     - wheat A0A8R7VE41;
     - maize B8A3T3, C4J0G3, C0HJ92, Zm00001eb228420;
     - Thlaspi A0AAU9SXF2.
9. **These minus-strand "relatives" are themselves antisense to expansin-like A genes.** A conserved gene's
   antisense translation is conserved too, so similarity alone shows nothing. The test was a blastx of each
   hit's own CDS against Swiss-Prot (`results/blastx_hit_cds_sprot.tsv`). A Swiss-Prot hit in a negative
   frame means the CDS reads an expansin in reverse.
   - All 9 grass proteins hit rice EXLA1/2/4 in a negative frame (E = 5e-16 to 8e-108).
     Os06g0725350 is EXLA4 read backwards at 100% identity.
   - The exception is Thlaspi A0AAU9SXF2, a sense ROOT HAIR SPECIFIC 17 protein. Its hit to the locus is
     weak (38% over 119 aa, E = 5e-4) and was treated as chance.
   - The frame +1 hits are sense expansin genes: A0A804RD91 (Zm00001eb402550) hits EXLA1 in frame +2.
   - So the 002590 reading frame has no homolog beyond other annotations of the same artifact: an expansin
     read on the wrong strand, in maize, barley, wheat and rice alike.

## Not done / open

- Supplementary Table S1 (primers) of Sun et al. could not be downloaded (MDPI returns 403 to scripts).
  Mapping the primers would pin the cloned sequence directly.
- `zea_*_counts.csv` contain TPM for Zm00001eb002590 (root logMaxTPM 2.2). Whether that signal comes from
  expansin reads (unstranded quantification) was not checked.
