"""Plot strand-separated RNA-seq depth and small RNAs at the Zm00001eb002580/002590 locus from the 05_locus_tables.sh output."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

STRAND_COLORS = {"+": "tab:blue", "-": "tab:red"}


def load_gene_models(gtf_path: str) -> pd.DataFrame:
    """Exon and CDS rows of a GTF as a DataFrame (1-based inclusive coordinates)."""
    columns = ["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attributes"]
    gtf = pd.read_csv(gtf_path, sep="\t", header=None, names=columns)
    mask = gtf["feature"].isin(["exon", "CDS"])
    models = pd.DataFrame(gtf.loc[mask, ["feature", "start", "end", "strand"]]).reset_index(drop=True)
    attributes = pd.Series(gtf.loc[mask, "attributes"]).reset_index(drop=True)
    models["transcript_id"] = attributes.str.extract(r'transcript_id "([^"]+)"', expand=False)
    return models


def srna_coverage(srna: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Number of small RNA alignments covering each position from `start` to `end`, per strand (columns '+' and '-')."""
    positions = np.arange(start, end + 1)
    coverage = pd.DataFrame(0, index=positions, columns=pd.Index(["+", "-"]))
    for read_start, read_end, strand in srna[["start", "end", "strand"]].itertuples(index=False):
        coverage.loc[max(read_start, start):min(read_end, end), strand] += 1
    return coverage


def srna_length_counts(srna: pd.DataFrame) -> pd.DataFrame:
    """Alignment counts per read length (rows) and strand (columns '+' and '-')."""
    counts = pd.crosstab(srna["length"], srna["strand"])
    return counts.reindex(columns=["+", "-"], fill_value=0)


def plot_gene_models(ax: Axes, models: pd.DataFrame) -> None:
    """Draw transcripts as lines with exon boxes (CDS taller); plus strand above zero, minus strand below."""
    for row_index, (transcript, rows) in enumerate(models.groupby("transcript_id")):
        strand = rows["strand"].iloc[0]
        y = (row_index + 1) * (1 if strand == "+" else -1)
        ax.plot([rows["start"].min(), rows["end"].max()], [y, y], color=STRAND_COLORS[strand], lw=1)
        for feature, exon_start, exon_end in rows[["feature", "start", "end"]].itertuples(index=False):
            height = 0.6 if feature == "CDS" else 0.3
            ax.add_patch(plt.Rectangle((exon_start, y - height / 2), exon_end - exon_start + 1, height,
                                       color=STRAND_COLORS[strand]))
        ax.text(rows["start"].min(), y + 0.45, f"{transcript} ({strand})", fontsize=7)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_yticks([])
    ax.set_ylabel("gene models")


def plot_locus(locus_dir: str, output_path: str) -> None:
    """Gene models, RNA-seq depth per RNA strand, small RNA coverage per strand, and small RNA lengths."""
    models = load_gene_models(os.path.join(locus_dir, "window.gtf"))
    depth = pd.read_csv(os.path.join(locus_dir, "rnaseq_depth.tsv"), sep="\t")
    srna = pd.read_csv(os.path.join(locus_dir, "srna_window.tsv"), sep="\t")
    start, end = int(depth["position"].min()), int(depth["position"].max())

    figure, axes = plt.subplots(5, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [1.2, 1, 1, 1, 1]})
    plot_gene_models(axes[0], models)
    for ax, column, strand in [(axes[1], "depth_from_plus", "+"), (axes[2], "depth_from_minus", "-")]:
        ax.fill_between(depth["position"], depth[column], color=STRAND_COLORS[strand], step="mid")
        ax.set_ylabel(f"RNA-seq depth\nRNA from {strand} strand")
    coverage = srna_coverage(srna, start, end)
    axes[3].fill_between(coverage.index, coverage["+"], color=STRAND_COLORS["+"], step="mid", label="+ strand")
    axes[3].fill_between(coverage.index, -coverage["-"], color=STRAND_COLORS["-"], step="mid", label="- strand")
    axes[3].axhline(0, color="grey", lw=0.5)
    axes[3].set_ylabel("small RNA alignments\n(+ up, - down)")
    axes[3].legend(fontsize=7)
    for ax in axes[:4]:
        ax.set_xlim(start, end)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[3].set_xlabel("chromosome 1 position (bp), B73 v5")

    lengths = srna_length_counts(srna)
    width = 0.4
    for offset, strand in [(-width / 2, "+"), (width / 2, "-")]:
        axes[4].bar(lengths.index + offset, lengths[strand], width, color=STRAND_COLORS[strand], label=f"{strand} strand")
    axes[4].set_xlabel("small RNA length (nt), all alignments in the window")
    axes[4].set_ylabel("alignments")
    axes[4].legend(fontsize=7)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_rnaseq_zoom(locus_dir: str, output_path: str, start: int, end: int) -> None:
    """Gene models and RNA-seq depth per RNA strand (+ up, - down), restricted to chr1:`start`-`end`."""
    models = load_gene_models(os.path.join(locus_dir, "window.gtf"))
    depth = pd.read_csv(os.path.join(locus_dir, "rnaseq_depth.tsv"), sep="\t")
    depth = depth[(depth["position"] >= start) & (depth["position"] <= end)]

    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
    plot_gene_models(axes[0], models)
    axes[1].fill_between(depth["position"], depth["depth_from_plus"], color=STRAND_COLORS["+"], step="mid",
                         label="RNA from + strand (expansin orientation)")
    axes[1].fill_between(depth["position"], -depth["depth_from_minus"], color=STRAND_COLORS["-"], step="mid",
                         label="RNA from - strand (002590 orientation)")
    axes[1].axhline(0, color="grey", lw=0.5)
    axes[1].set_ylabel("RNA-seq depth\n(+ up, - down)")
    axes[1].legend(fontsize=7)
    axes[1].set_xlim(start, end)
    axes[1].ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[1].set_xlabel("chromosome 1 position (bp), B73 v5")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        plot_rnaseq_zoom(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        plot_locus(sys.argv[1], sys.argv[2])
