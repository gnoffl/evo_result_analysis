"""Extract the Zm00001eb002580/002590 window from the RNA-seq and small RNA BAMs into small tables (calls samtools)."""
import gzip
import os
import shutil
import subprocess
import sys
from collections import Counter
from typing import Iterator, List, Optional, Tuple

# `samtools view` prints one alignment per line in SAM format, tab-separated. Columns used here, counted from 0:
#   1 FLAG   sum of yes/no properties, each a power of two (SAM specification, section 1.4), e.g.
#            83 = 64 (read 1) + 16 (on the minus strand) + 2 (proper pair) + 1 (paired); decode with `samtools flags 83`
#   3 POS    leftmost aligned genome position, 1-based
#   4 MAPQ   mapping quality; HISAT2 writes 60 for reads aligned to exactly one place, 0 or 1 for several places
#   5 CIGAR  how the read aligns; an "N" marks a skipped stretch of genome, i.e. an intron
#   9 SEQ    read sequence, always written as it reads on the genome's plus strand
#   11 onwards: optional tags "TAG:TYPE:VALUE", e.g. "XS:A:+" (HISAT2) or "XM:i:3" (Bowtie)
# samtools -f <names> keeps alignments that have these flag properties, -F <names> drops them.
FLAG_REVERSE = 16  # FLAG bit "read aligned to the minus strand", for checking it in Python
UNIQUE_MAPQ = 60

# dUTP library: read 1 is the reverse complement of the RNA, read 2 carries the RNA's own sequence.
# samtools filter expressions that select reads by the strand of the RNA they came from:
FROM_PLUS = "(flag.read1 && flag.reverse) || (flag.read2 && !flag.reverse)"
FROM_MINUS = "(flag.read1 && !flag.reverse) || (flag.read2 && flag.reverse)"

# GTF columns, counted from 0: 0 chromosome, 2 feature type, 3 start, 4 end (1-based, inclusive), 8 attributes
Interval = Tuple[int, int]  # 1-based, inclusive


def samtools(*arguments: str) -> str:
    """Run samtools with `arguments` and return what it prints."""
    return subprocess.run(["samtools", *arguments], check=True, capture_output=True, text=True).stdout


def sam_records(*arguments: str) -> Iterator[List[str]]:
    """Stream the lines of `samtools view <arguments>` as lists of SAM columns."""
    with subprocess.Popen(["samtools", "view", *arguments], stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        for line in process.stdout:
            yield line.rstrip("\n").split("\t")
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, process.args)


def tag_value(fields: List[str], tag: str) -> Optional[str]:
    """Value of the optional SAM tag `tag` (e.g. "XS"), or None if the alignment does not have it."""
    for field in fields[11:]:
        if field.startswith(tag + ":"):
            return field.split(":", 2)[2]
    return None


def window_gtf_lines(gtf_path: str, chrom: str, start: int, end: int) -> List[str]:
    """GTF lines whose feature overlaps chrom:start-end."""
    lines = []
    with open(gtf_path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if fields[0] == chrom and int(fields[3]) <= end and int(fields[4]) >= start:
                lines.append(line)
    return lines


def feature_intervals(gtf_lines: List[str], feature: str, gene_id: str) -> List[Interval]:
    """Intervals of one feature type (e.g. "exon") of one gene, with overlapping or touching intervals merged."""
    intervals = []
    for line in gtf_lines:
        fields = line.split("\t")
        if fields[2] == feature and f'gene_id "{gene_id}"' in fields[8]:
            intervals.append((int(fields[3]), int(fields[4])))
    merged: List[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def write_bed(path: str, chrom: str, intervals: List[Interval]) -> None:
    """Write intervals as BED, which counts from 0 and excludes the start: 1-based (s, e) becomes (s - 1, e)."""
    with open(path, "w") as handle:
        for start, end in intervals:
            handle.write(f"{chrom}\t{start - 1}\t{end}\n")


def write_tsv(path: str, header: List[str], rows: List[tuple]) -> None:
    """Write a header line and rows as a tab-separated file."""
    with open(path, "w") as handle:
        for row in [header, *rows]:
            handle.write("\t".join(str(value) for value in row) + "\n")


def read1_rna_strand(flag: int) -> str:
    """Strand of the RNA a read 1 came from; read 1 is the RNA's reverse complement, so the strand is swapped."""
    return "+" if flag & FLAG_REVERSE else "-"


def strand_check_counts(records: Iterator[List[str]]) -> Counter:
    """Count spliced read 1s by (strand of the splice motif from HISAT2's XS tag, strand from the dUTP rule)."""
    counts: Counter = Counter()
    for fields in records:
        if "N" in fields[5]:
            counts[(tag_value(fields, "XS") or "none", read1_rna_strand(int(fields[1])))] += 1
    return counts


def srna_row(fields: List[str]) -> Tuple[int, int, str, int, str, str]:
    """Start, end, strand, length, number of genome places (Bowtie's XM tag) and sequence of one small RNA alignment.

    Small RNA reads carry the RNA's own sequence, so the strand they align to is the RNA's strand.
    """
    start, sequence = int(fields[3]), fields[9]
    strand = "-" if int(fields[1]) & FLAG_REVERSE else "+"
    return start, start + len(sequence) - 1, strand, len(sequence), tag_value(fields, "XM") or "NA", sequence


def read_length_counts(fastq_gz: str) -> Counter:
    """Number of reads per length in a gzipped FASTQ, where every 4-line record has its sequence on line 2."""
    counts: Counter = Counter()
    with gzip.open(fastq_gz, "rt") as handle:
        for line_number, line in enumerate(handle):
            if line_number % 4 == 1:
                counts[len(line.rstrip("\n"))] += 1
    return counts


def write_rnaseq_window(rna_bam: str, region: str, out: str) -> None:
    """Split uniquely mapped reads in `region` by RNA strand into two BAMs and write per-base depth of both."""
    for name, expression in [("from_plus", FROM_PLUS), ("from_minus", FROM_MINUS)]:
        bam = os.path.join(out, f"rnaseq_{name}.bam")
        samtools("view", "-b", "-q", str(UNIQUE_MAPQ), "-e", expression, "-o", bam, rna_bam, region)
        samtools("index", bam)
    # samtools depth -a prints every position: chromosome, position, depth in the first BAM, depth in the second BAM
    depth = samtools("depth", "-a", "-r", region,
                     os.path.join(out, "rnaseq_from_plus.bam"), os.path.join(out, "rnaseq_from_minus.bam"))
    rows = [tuple(line.split("\t")[1:]) for line in depth.splitlines()]
    write_tsv(os.path.join(out, "rnaseq_depth.tsv"), ["position", "depth_from_plus", "depth_from_minus"], rows)


def write_feature_counts(rna_bam: str, out: str, beds: List[str]) -> None:
    """Fragments per feature and RNA strand, counted once each via read 1; unique alignments and all primary ones."""
    rows = []
    for bed in beds:
        for alignments, min_mapq in [("unique", UNIQUE_MAPQ), ("all", 0)]:
            counts = [samtools("view", "-c", "-M", "-f", "READ1", "-F", "SECONDARY",
                               "-q", str(min_mapq), "-e", expression, "-L", os.path.join(out, f"{bed}.bed"),
                               rna_bam).strip()
                      for expression in [FROM_PLUS, FROM_MINUS]]
            rows.append((bed, alignments, *counts))
    write_tsv(os.path.join(out, "rnaseq_counts.tsv"), ["feature", "alignments", "from_plus", "from_minus"], rows)


def main(work: str, gtf: str, rna_run: str, srna_run: str, chrom: str, start: int, end: int) -> None:
    """Write all locus tables to <work>/locus."""
    out = os.path.join(work, "locus")
    os.makedirs(out, exist_ok=True)
    region = f"{chrom}:{start}-{end}"
    rna_bam = os.path.join(work, "rnaseq", f"{rna_run}.bam")
    srna_bam = os.path.join(work, "srna", f"{srna_run}.bam")
    for summary in ["rnaseq/hisat2_summary.txt", "rnaseq/fastp.json", "srna/bowtie_summary.txt"]:
        shutil.copy(os.path.join(work, summary), out)

    # 1. annotation in the window, and BED files of the two features we count reads on
    gtf_lines = window_gtf_lines(gtf, chrom, start, end)
    with open(os.path.join(out, "window.gtf"), "w") as handle:
        handle.writelines(gtf_lines)
    write_bed(os.path.join(out, "expansin_exons.bed"), chrom, feature_intervals(gtf_lines, "exon", "Zm00001eb002580"))
    write_bed(os.path.join(out, "002590_cds.bed"), chrom, feature_intervals(gtf_lines, "CDS", "Zm00001eb002590"))

    # 2. genome-wide check of the dUTP rule on uniquely mapped, primary read 1s
    counts = strand_check_counts(sam_records("-f", "READ1", "-F", "SECONDARY", "-q", str(UNIQUE_MAPQ), rna_bam))
    write_tsv(os.path.join(out, "strand_check.tsv"), ["xs_splice_motif", "dutp_rule", "read1_count"],
              [(xs, dutp, count) for (xs, dutp), count in sorted(counts.items())])

    # 3. and 4. RNA-seq in the window, and fragment counts per feature
    write_rnaseq_window(rna_bam, region, out)
    write_feature_counts(rna_bam, out, ["expansin_exons", "002590_cds"])

    # 5. small RNA alignments in the window
    srna_window_bam = os.path.join(out, "srna_window.bam")
    samtools("view", "-b", "-o", srna_window_bam, srna_bam, region)
    samtools("index", srna_window_bam)
    write_tsv(os.path.join(out, "srna_window.tsv"),
              ["start", "end", "strand", "length", "n_alignments", "sequence_genome_plus"],
              [srna_row(fields) for fields in sam_records(srna_window_bam)])

    # 6. length distribution of all small RNA reads (plant small RNAs should peak at 21 and 24 nt)
    lengths = read_length_counts(os.path.join(work, "fastq", f"{srna_run}.fastq.gz"))
    write_tsv(os.path.join(out, "srna_lengths_all.tsv"), ["length", "reads"], sorted(lengths.items()))


if __name__ == "__main__":
    # arguments, in order: work folder, GTF, RNA-seq run, small RNA run, chromosome, window start, window end
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7]))
