# Paths shared by all strand_mapping scripts (server paths). For another machine, copy this file and edit it.
ENV=/mnt/data/personal/gernot/environments/arc_strand_mapping
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # the folder this file is in (strand_mapping/)
WORK="$SCRIPTS/data"  # all downloads, indices, BAMs, tables and job logs; gitignored
GENOME=/mnt/data/personal/gernot/Code/deepCRE_reimplemented/src/deepCRE/genome/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.dna.toplevel.fa  # md5 145be3d896b97f420a7ea8d18ec5ddd0
GTF=/mnt/data/personal/gernot/Code/deepCRE_reimplemented/src/deepCRE/gene_models/Zea_mays.Zm-B73-REFERENCE-NAM-5.0.52.gtf  # md5 b4b83e88a44f48d3dc198664b9cbfcc0

RNA_RUN=SRR4237219   # SRX2158455: strand-specific (dUTP) poly-A RNA-seq, RIL64 root, drought, rep II, 2x150 nt
SRNA_RUN=SRR4237227  # SRX2158463: small RNA-seq, same sample group, single-end, deposited already trimmed to 18-30 nt

WINDOW_CHROM=1
WINDOW_START=7290000  # Zm00001eb002580 (+) and Zm00001eb002590 (-) with ~10 kb flanks; no other gene in it
WINDOW_END=7310000
