# Is the minus strand at Zm00001eb002590 transcribed, and does it give small RNAs?

Started 2026-11-13. Data: BioProject PRJNA294848 (Sichuan Agricultural University), maize line RIL64
(AC7643 x AC7729/TZSRW), root, 24 h 10 % PEG8000 (drought), replicate II:

- SRR4237219 (SRX2158455): strand-specific poly-A RNA-seq, dUTP method, 2x150 nt, 41.4 M pairs.
- SRR4237227 (SRX2158463): small RNA-seq, single-end, 18.7 M reads, adapters already removed by the submitter.
  The raw read length is not known: the protocol text says "HiSeq 2500 SE50", but the instrument field says
  HiSeq 4000, and no untrimmed files were deposited.
  Evidence for trimming (first 100,000 reads): lengths vary from 18 to 30 nt (raw reads of one run all have the same length); no read contains the first 8 nt of the Illumina
  small RNA 3' adapter (`TGGAATTC`) or of the TruSeq adapter; read ends match the adapter's first 6 nt no more often than chance
  (21 vs. 24 expected). Reads with an adapter remnant would fail Bowtie's end-to-end alignment, not mis-map.

Reference: B73 v5 genome and Ensembl 52 GTF (same md5 on server and laptop, see `config.sh`).
RIL64 is not B73; zero reads could also mean the locus differs in RIL64. Expansin reads are the check.

## Run order (on the cluster, from birr)

`config.sh` holds every path. Environment: `environment.yml` (created at
`/mnt/data/personal/gernot/environments/arc_strand_mapping`; it also contains cutadapt 5.2, which is not used).

One cluster job runs everything (submit from `strand_mapping/`):

```bash
mkdir -p data && cd data && qsub ../run_all.sh ../config.sh
```

`run_all.sh` runs `01_download.sh` to `05_locus_tables.sh` one after the other on one compute node (8 cores) and
stops at the first step that fails, e.g. at a wrong md5. It needs internet on the compute node (not checked before
the first run). Outputs and the job log `strand_002590.o<job ID>` go to `data/`. Each step can also be submitted on
its own with `qsub ../<step>.sh ../config.sh`.

Then copy `data/locus/` from the server into the same place in the local repo and plot on the laptop:

```bash
conda run -n deepCREshap python -m workflows.hoffie.zm00001eb002590_identity.strand_mapping.plot_locus \
    src/workflows/hoffie/zm00001eb002590_identity/strand_mapping/data/locus locus.png
```

Appending `<start> <end>` instead plots only gene models and per-strand RNA-seq depth in that range, e.g.
`... data/locus locus_rnaseq_zoom.png 7298700 7301750`.

## Tested

On the laptop with chr1:1-7,400,000 as genome, the first 39,000 RNA-seq pairs and 100,000 small RNA reads, plus
simulated reads of known strand (20 plus-strand pairs at 7300600-7300899, 10 minus-strand pairs at
7300100-7300399, 5x 21 nt minus, 3x 24 nt plus). All counts and positions came out as simulated.
`locus_tables.py` replaced an earlier bash/awk version of `05_locus_tables.sh`; on the test data all 14 outputs
were identical between the two (BAMs compared by their reads).
On the real 39,000 pairs, the dUTP rule (read 1 = reverse complement of the RNA) agreed with the splice-motif
strand (HISAT2 `XS` tag) for 57 of 61 spliced read 1s.
