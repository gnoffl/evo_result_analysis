"""
Supplementary figure (2x2): net nucleotide change for the four SSR combinations.

Panels (gene set x deepCRE SSR model), regular extraction window:
  A  A. thaliana genes x A. thaliana model   (cognate)
  B  A. thaliana genes x Z. mays     model   (heterologous)
  C  Z. mays     genes x A. thaliana model   (heterologous)
  D  Z. mays     genes x Z. mays     model   (cognate)

Curves are recomputed from analyzed_data/all_mutated_sequences_*.json with the
same rolling-mean logic as analyze_mutations.make_line_plot_rolling_window, so
all four panels share one y-scale and the net changes are directly comparable.
Styling and colour code follow figure 3 (A green, C blue, G orange, T red).

Run with:
  python src/analysis/MSR_SSR_regular_shifted_analysis/scripts/supplementary_figure_julian.py
"""

import math
import os
import re
import json
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))   # .../src

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(_SRC, "analysis", "analyzed_data")
OUT_DIR = os.path.join(os.path.dirname(_HERE), "outputs", "figures")
OUT_NAME = "supplementary_figure_julian"
WINDOW_SIZE = 31
SEQUENCE_LENGTH = 3020
PADDING = 20

# Colour code of figure 3
COLORS = {"A": "#00A651", "C": "#1F51E0", "G": "#F5A623", "T": "#EE1C25"}
BASES = ["A", "C", "G", "T"]

# SSR runs, regular extraction window (same runs as the summary_4plot "*_ssr_regular" figures)
PANELS = [
    {"tag": "A", "run_id": "arabido_genes_arabido_model_260211_114131_472094",
     "title": "$\\it{A.\\ thaliana}$ genes × $\\it{A.\\ thaliana}$ model"},
    {"tag": "B", "run_id": "arabido_genes_zea_model_260212_171816_742924",
     "title": "$\\it{A.\\ thaliana}$ genes × $\\it{Z.\\ mays}$ model"},
    {"tag": "C", "run_id": "zea_genes_arabido_model_260212_173228_555517",
     "title": "$\\it{Z.\\ mays}$ genes × $\\it{A.\\ thaliana}$ model"},
    {"tag": "D", "run_id": "Zea_genes_zea_model_260205_161946_025544",
     "title": "$\\it{Z.\\ mays}$ genes × $\\it{Z.\\ mays}$ model"},
]


# ── Data ──────────────────────────────────────────────────────────────────────

MUTATION_REGEX = re.compile(r"(\d+)([ACGT])([ACGT])")


def parse_sequence(mutation_string: str) -> Tuple[List[Tuple[int, str, str]], float]:
    """Parse one 'posREFMUT…|fitness' entry (same format as MutatedSequence.from_string)."""
    mutations_part, fitness_part = mutation_string.strip().split("|")
    mutations = [(int(pos), ref, mut)
                 for pos, ref, mut in MUTATION_REGEX.findall(mutations_part.strip())]
    return sorted(set(mutations)), float(fitness_part)


def closest_fitness(sequences: List[Tuple[List[Tuple[int, str, str]], float]],
                    fitness: float) -> Tuple[List[Tuple[int, str, str]], float]:
    """Binary search over the Pareto front, mirroring
    MutationsGene.get_equal_or_next_closest_fitness (sequences sorted by mutation count)."""
    fitness_increasing = sequences[0][1] <= sequences[-1][1]
    left, right = 0, len(sequences) - 1
    while left <= right:
        mid = (left + right) // 2
        if sequences[mid][1] < fitness:
            left, right = (mid + 1, right) if fitness_increasing else (left, mid - 1)
        elif sequences[mid][1] > fitness:
            left, right = (left, mid - 1) if fitness_increasing else (mid + 1, right)
        else:
            return sequences[mid]
    return sequences[min(left, len(sequences) - 1)]


def collect_run(run_id: str) -> Tuple[Dict[int, Dict[str, int]], List[int]]:
    """Net-change counts per position and the per-gene half-max mutational burden."""
    path = os.path.join(DATA_DIR, f"all_mutated_sequences_{run_id}.json")
    with open(path, "r") as f:
        mutation_data = json.load(f)

    from_dict: Dict[int, Dict[str, int]] = {}
    to_dict: Dict[int, Dict[str, int]] = {}
    half_max_mutations: List[int] = []

    for gene, data in tqdm(mutation_data.items(), desc=f"  {run_id[:38]}", leave=False):
        generations = {int(gen): seqs for gen, seqs in data.items() if gen != "reference_sequence"}
        final_generation = max(generations)
        sequences = sorted((parse_sequence(seq) for seq in generations[final_generation]),
                           key=lambda item: len(item[0]))
        min_fit, max_fit = sequences[0][1], sequences[-1][1]

        max_seq = closest_fitness(sequences, max_fit)
        half_max_seq = closest_fitness(sequences, (min_fit + max_fit) / 2.0)
        half_max_mutations.append(len(half_max_seq[0]))

        for position, ref_base, mut_base in max_seq[0]:
            mut_from = from_dict.setdefault(position, {})
            mut_from[ref_base] = mut_from.get(ref_base, 0) + 1
            mut_to = to_dict.setdefault(position, {})
            mut_to[mut_base] = mut_to.get(mut_base, 0) + 1

    diff_dict = {
        position: {base: to_dict[position].get(base, 0) - from_dict[position].get(base, 0)
                   for base in BASES}
        for position in from_dict.keys()
    }
    return diff_dict, half_max_mutations


def rolling_curves(diff_dict: Dict[int, Dict[str, int]]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Rolling-mean net change per base, with the TSS/TTS gap blanked out.

    Mirrors analyze_mutations.make_line_plot_rolling_window.
    """
    results: Dict[str, np.ndarray] = {}
    for letter in BASES:
        counts = np.array([diff_dict.get(x, {}).get(letter, 0) for x in range(SEQUENCE_LENGTH)])
        results[letter] = np.convolve(counts, np.ones(WINDOW_SIZE) / WINDOW_SIZE, mode="valid")

    cutoff = WINDOW_SIZE / 2 - 0.5
    n = len(results["A"])
    indexes = np.arange(n) + cutoff
    start = math.ceil((n - PADDING) // 2 - cutoff)
    end = math.ceil((n + PADDING) // 2 + cutoff)
    results = {letter: np.concatenate((values[:start], np.full(end - start, np.nan), values[end:]))
               for letter, values in results.items()}
    return indexes, results


# ── Plot ──────────────────────────────────────────────────────────────────────

def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.8,
        "grid.color": "#cccccc",
        "grid.linewidth": 0.6,
    })


def draw_panel(ax, panel: dict, indexes: np.ndarray, curves: Dict[str, np.ndarray]) -> None:
    for letter in BASES:
        ax.plot(indexes, curves[letter], label=letter, color=COLORS[letter], linewidth=1.8)

    ax.axhline(0, color="#555555", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-60, SEQUENCE_LENGTH + 60)
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax.set_xticklabels([0, 500, "1000\nTSS", 1500, "2000\nTTS", 2500, 3000], fontsize=9)
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(True, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(panel["title"], fontsize=10, pad=8)
    ax.text(-0.09, 1.06, panel["tag"], transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    style()

    print("Collecting mutation data for the four SSR runs …")
    data = {}
    for panel in PANELS:
        diff_dict, half_max = collect_run(panel["run_id"])
        indexes, curves = rolling_curves(diff_dict)
        data[panel["tag"]] = (indexes, curves)
        print(f"  ✓ {panel['tag']}  {panel['run_id']}: {len(half_max)} genes, "
              f"median half-max burden {np.median(half_max):.0f} mutations "
              f"(IQR {np.percentile(half_max, 25):.0f}–{np.percentile(half_max, 75):.0f})")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    for ax, panel in zip(axes.flat, PANELS):
        indexes, curves = data[panel["tag"]]
        draw_panel(ax, panel, indexes, curves)

    for ax in axes.flat:
        # y-axis label and ticks on both columns, despite the shared scale
        ax.set_ylabel("Frequency", fontsize=10)
        ax.tick_params(axis="y", labelleft=True)
    for ax in axes[1, :]:
        ax.set_xlabel("Position in Sequence", fontsize=10)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 0.005), columnspacing=3.0, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    for ext in ("png", "pdf"):
        out_path = os.path.join(OUT_DIR, f"{OUT_NAME}.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
