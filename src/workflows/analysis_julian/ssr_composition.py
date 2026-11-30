"""Nucleotide-composition shift of SSR-optimized genes (from Julian's analysis), for supplementary figure S2.

Per gene the max-fitness sequence of the final Pareto front is used. A species'
"native" composition is the pooled composition of all its annotated genes, extracted
in the same frame by extract_native_genomes.sh.
"""

from typing import Dict, List

import numpy as np
from deepCRE.utils import one_hot_encode
from scipy.special import rel_entr

from analysis.mutations.summarize_mutations import MutatedSequence, load_mutations_from_json
from workflows.compare_reruns.compare_runs import extract_gene_key

WINDOW_SIZE = 31


def load_sequences(path: str) -> Dict[str, MutatedSequence]:
    """Max-fitness sequence of each gene's final front, keyed by gene key."""
    selected = {}
    for gene, mutations_gene in load_mutations_from_json(path).items():
        final_generation = max(mutations_gene.generation_dict)
        _, max_fit = mutations_gene.get_init_and_optimal_fitness_generation(final_generation)
        selected[extract_gene_key(gene)] = mutations_gene.get_equal_or_next_closest_fitness(final_generation, max_fit)
    return selected


def gc(seq: str) -> float:
    """GC fraction of seq, ignoring N."""
    gc_count = seq.count("G") + seq.count("C")
    return gc_count / (gc_count + seq.count("A") + seq.count("T"))


def one_hot(seqs: List[str]) -> np.ndarray:
    """(n_genes, length, 4) one-hot in A/C/G/T order; N rows are all zero."""
    return np.stack([one_hot_encode(seq) for seq in seqs])


def profile_from_counts(counts: np.ndarray) -> np.ndarray:
    """Rolling-window A/C/G/T frequencies from gene-pooled (length, 4) counts; shape (length - WINDOW_SIZE + 1, 4)."""
    csum = np.cumsum(np.vstack([np.zeros((1, 4)), counts]), axis=0)
    smoothed = csum[WINDOW_SIZE:] - csum[:-WINDOW_SIZE]
    denominator = smoothed.sum(axis=1, keepdims=True)
    return smoothed / denominator


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Mean over windows (rows) of the Jensen-Shannon divergence (bits, range 0-1)."""
    m = (p + q) / 2
    return float(np.mean((rel_entr(p, m) + rel_entr(q, m)).sum(axis=1) / 2 / np.log(2)))


def jsd_before_after(before: np.ndarray, after: np.ndarray, native: np.ndarray, n_boot: int,
                     rng: np.random.Generator) -> Dict[str, List[float]]:
    """JSD of the pooled before / after profiles to a native profile, with 95 % gene-bootstrap CIs.

    Args:
        before, after: (n_genes, length, 4) one-hot, paired by gene.
        native: native profile, (length - WINDOW_SIZE + 1, 4).

    Returns:
        {"before" | "after" | "delta": [value, ci_low, ci_high]}; delta = after - before.
    """
    def values(idx: np.ndarray) -> np.ndarray:
        jsd_before = jsd(profile_from_counts(before[idx].sum(axis=0)), native)
        jsd_after = jsd(profile_from_counts(after[idx].sum(axis=0)), native)
        return np.array([jsd_before, jsd_after, jsd_after - jsd_before])

    observed = values(np.arange(len(before)))
    boot = np.array([values(rng.integers(0, len(before), len(before))) for _ in range(n_boot)])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return {key: [float(observed[i]), float(low[i]), float(high[i])] for i, key in enumerate(["before", "after", "delta"])}


def load_native_sequences(path: str) -> np.ndarray:
    """ASCII codes of all sequences of an extract_sequences FASTA, shape (n_genes, length)."""
    with open(path) as f:
        sequences = f.read().splitlines()[1::2]
    return np.frombuffer("".join(sequences).encode(), dtype=np.uint8).reshape(len(sequences), -1)


def base_counts(sequences: np.ndarray) -> np.ndarray:
    """A/C/G/T counts per position summed over genes, shape (length, 4), from (n_genes, length) ASCII codes."""
    return np.stack([(sequences == ord(base)).sum(axis=0) for base in "ACGT"], axis=1)


def jsd_null(native: np.ndarray, native_profile: np.ndarray, n_genes: int, n_draws: int,
             rng: np.random.Generator) -> float:
    """Mean JSD to the native profile of n_genes native genes drawn without replacement.

    Args:
        native: (n_native_genes, length) ASCII codes, as from load_native_sequences.
        native_profile: profile of all native genes, (length - WINDOW_SIZE + 1, 4).
    """
    return float(np.mean([
        jsd(profile_from_counts(base_counts(native[rng.choice(len(native), n_genes, replace=False)])), native_profile)
        for _ in range(n_draws)
    ]))
