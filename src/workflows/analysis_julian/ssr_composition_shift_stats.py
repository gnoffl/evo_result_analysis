"""
Quantifies whether SSR models shift the nucleotide composition of heterologous
genes toward the composition of their own (training) species.

Uses the same four SSR runs (regular extraction window) and the same per-gene
sequence choice (max-fitness Pareto sequence of the final generation) as
supplementary_figure_julian.py. Cognate and heterologous runs share identical
gene sets, so the model effect can be tested pairwise per gene.

Native reference composition per species = the unmutated reference sequences of
that species' gene set (105 A. thaliana / 100 Z. mays genes), i.e. a proxy for
the training distribution, not the full training set.

Outputs (outputs/reports/ssr_composition_shift_stats.*):
  1. GC content before / after, gap closure toward the model species, and the
     paired model effect (same genes, heterologous minus cognate model).
  2. Mutation classes: A/T->G/C (W->S) vs G/C->A/T (S->W).
  3. Jensen-Shannon divergence of per-position A/C/G/T profiles (rolling window)
     between optimised genes and the native gene set of each species.
  4. Pearson correlation between the net-change line plots of the four panels.

Run with:
  python src/analysis/MSR_SSR_regular_shifted_analysis/scripts/ssr_composition_shift_stats.py
"""

import os
import json
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon, pearsonr

from supplementary_figure_julian import (
    DATA_DIR, WINDOW_SIZE, SEQUENCE_LENGTH, BASES, PANELS,
    parse_sequence, closest_fitness, collect_run, rolling_curves,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(_HERE), "outputs", "reports")
OUT_NAME = "ssr_composition_shift_stats"

REGIONS = {
    "whole": (0, SEQUENCE_LENGTH),
    "promoter (0-1000)": (0, 1000),
    "5' gene (1000-1500)": (1000, 1500),
    "3' gene (1520-2020)": (1520, 2020),
    "terminator (2020-3020)": (2020, SEQUENCE_LENGTH),
}
N_BOOT = 1000
RNG = np.random.default_rng(0)

# run_id per (gene species, model species), taken from the supplementary figure panels
RUN = {
    ("ara", "ara"): PANELS[0]["run_id"],
    ("ara", "zea"): PANELS[1]["run_id"],
    ("zea", "ara"): PANELS[2]["run_id"],
    ("zea", "zea"): PANELS[3]["run_id"],
}
NAME = {"ara": "A. thaliana", "zea": "Z. mays"}


# ── Data ──────────────────────────────────────────────────────────────────────

def load_sequences(run_id: str, target: str = "max") -> Dict[str, Dict[str, str]]:
    """Reference and optimised sequence per gene (gene id without run timestamp)."""
    with open(os.path.join(DATA_DIR, f"all_mutated_sequences_{run_id}.json")) as f:
        mutation_data = json.load(f)

    genes = {}
    for gene, data in mutation_data.items():
        reference = data["reference_sequence"]
        generations = {int(gen): seqs for gen, seqs in data.items() if gen != "reference_sequence"}
        sequences = sorted((parse_sequence(seq) for seq in generations[max(generations)]),
                           key=lambda item: len(item[0]))
        min_fit, max_fit = sequences[0][1], sequences[-1][1]
        fitness = max_fit if target == "max" else (min_fit + max_fit) / 2.0
        mutations = closest_fitness(sequences, fitness)[0]

        optimised = list(reference)
        for position, ref_base, mut_base in mutations:
            assert reference[position] == ref_base, (gene, position)
            optimised[position] = mut_base
        gene_id = "_".join(gene.split("_")[:-3])
        genes[gene_id] = {"before": reference, "after": "".join(optimised),
                          "mutations": mutations}
    return genes


def gc(seq: str, start: int, end: int) -> float:
    window = seq[start:end]
    gc_count = window.count("G") + window.count("C")
    at_count = window.count("A") + window.count("T")
    return gc_count / (gc_count + at_count)


def one_hot(seqs: List[str]) -> np.ndarray:
    """(n_genes, length, 4) one-hot; N rows are all zero."""
    lookup = {b: i for i, b in enumerate(BASES)}
    arr = np.zeros((len(seqs), SEQUENCE_LENGTH, 4))
    for g, seq in enumerate(seqs):
        for p, base in enumerate(seq):
            if base in lookup:
                arr[g, p, lookup[base]] = 1
    return arr


def profile(onehot: np.ndarray) -> np.ndarray:
    """Per-position base frequencies pooled over genes and a rolling window."""
    counts = onehot.sum(axis=0)
    kernel = np.ones(WINDOW_SIZE)
    smoothed = np.stack([np.convolve(counts[:, b], kernel, mode="valid") for b in range(4)], axis=1)
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Mean over positions of the Jensen-Shannon divergence (bits, range 0-1)."""
    m = (p + q) / 2

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, a * np.log2(a / b), 0).sum(axis=1)

    return float(np.mean(0.5 * kl(p, m) + 0.5 * kl(q, m)))


# ── Analyses ──────────────────────────────────────────────────────────────────

def gc_analysis(runs, report):
    report["gc"] = {}
    for region, (start, end) in REGIONS.items():
        native = {sp: np.mean([gc(g["before"], start, end) for g in runs[(sp, sp)].values()])
                  for sp in ("ara", "zea")}
        block = {"native_gc": native, "runs": {}, "model_effect": {}}
        for (gene_sp, model_sp), genes in runs.items():
            before = np.array([gc(g["before"], start, end) for g in genes.values()])
            after = np.array([gc(g["after"], start, end) for g in genes.values()])
            other = "zea" if gene_sp == "ara" else "ara"
            gap = native[other] - before.mean()
            block["runs"][f"{gene_sp}_genes_{model_sp}_model"] = {
                "gc_before": before.mean(), "gc_after": after.mean(),
                "delta_pp": 100 * (after - before).mean(),
                "wilcoxon_p": float(wilcoxon(after, before).pvalue) if np.any(after != before) else 1.0,
                # share of the gap to the other species' native GC that was closed
                "gap_closed_toward_other_species": (after.mean() - before.mean()) / gap,
            }
        for gene_sp in ("ara", "zea"):
            other = "zea" if gene_sp == "ara" else "ara"
            cog, het = runs[(gene_sp, gene_sp)], runs[(gene_sp, other)]
            ids = sorted(set(cog) & set(het))
            diff = np.array([gc(het[i]["after"], start, end) - gc(cog[i]["after"], start, end)
                             for i in ids])
            block["model_effect"][f"{gene_sp}_genes"] = {
                "n_genes": len(ids),
                "gc_after_heterologous_minus_cognate_pp": 100 * diff.mean(),
                "genes_toward_model_species": float(np.mean(np.sign(diff) == np.sign(native[other] - native[gene_sp]))),
                "wilcoxon_p": float(wilcoxon(diff).pvalue),
            }
        report["gc"][region] = block


def mutation_class_analysis(runs, report):
    report["mutation_classes"] = {}
    for (gene_sp, model_sp), genes in runs.items():
        w2s = s2w = neutral = 0
        for g in genes.values():
            for _, ref, mut in g["mutations"]:
                if ref in "AT" and mut in "GC":
                    w2s += 1
                elif ref in "GC" and mut in "AT":
                    s2w += 1
                else:
                    neutral += 1
        total = w2s + s2w + neutral
        report["mutation_classes"][f"{gene_sp}_genes_{model_sp}_model"] = {
            "n_mutations": total, "AT_to_GC": w2s / total, "GC_to_AT": s2w / total,
            "AT_AT_or_GC_GC": neutral / total,
        }


def jsd_analysis(runs, report):
    native_oh = {sp: one_hot([g["before"] for g in runs[(sp, sp)].values()]) for sp in ("ara", "zea")}
    native = {sp: profile(oh) for sp, oh in native_oh.items()}

    # noise floor: two random halves of the same native gene set
    floor = {}
    for sp, oh in native_oh.items():
        vals = []
        for _ in range(200):
            idx = RNG.permutation(len(oh))
            vals.append(jsd(profile(oh[idx[: len(oh) // 2]]), profile(oh[idx[len(oh) // 2:]])))
        floor[sp] = float(np.mean(vals))

    report["jsd"] = {
        "between_native_gene_sets": jsd(native["ara"], native["zea"]),
        "noise_floor_half_split": floor,
        "runs": {},
    }
    for (gene_sp, model_sp), genes in runs.items():
        before = one_hot([g["before"] for g in genes.values()])
        after = one_hot([g["after"] for g in genes.values()])
        entry = {}
        for target in ("ara", "zea"):
            j_before = jsd(profile(before), native[target])
            j_after = jsd(profile(after), native[target])
            # gene-level bootstrap of the change
            boot = []
            for _ in range(N_BOOT):
                idx = RNG.integers(0, len(before), len(before))
                boot.append(jsd(profile(after[idx]), native[target]) - jsd(profile(before[idx]), native[target]))
            entry[f"to_native_{target}"] = {
                "before": j_before, "after": j_after, "delta": j_after - j_before,
                "delta_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            }
        report["jsd"]["runs"][f"{gene_sp}_genes_{model_sp}_model"] = entry


def line_similarity_analysis(report):
    """Pearson r between the rolling net-change curves (all 4 bases concatenated)."""
    curves = {}
    for panel in PANELS:
        diff_dict, _ = collect_run(panel["run_id"])
        _, rolled = rolling_curves(diff_dict)
        vec = np.concatenate([rolled[b] for b in BASES])
        curves[panel["tag"]] = vec[~np.isnan(vec)]
    tags = [p["tag"] for p in PANELS]
    report["net_change_line_correlation"] = {
        "panels": {p["tag"]: p["run_id"] for p in PANELS},
        "pearson_r": {f"{a}-{b}": float(pearsonr(curves[a], curves[b])[0])
                      for i, a in enumerate(tags) for b in tags[i + 1:]},
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {}
    for target in ("max", "half_max"):
        runs = {key: load_sequences(run_id, target) for key, run_id in RUN.items()}
        sub = {}
        gc_analysis(runs, sub)
        mutation_class_analysis(runs, sub)
        if target == "max":
            jsd_analysis(runs, sub)
        report[f"{target}_fitness_sequence"] = sub
    line_similarity_analysis(report)

    out_path = os.path.join(OUT_DIR, f"{OUT_NAME}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
