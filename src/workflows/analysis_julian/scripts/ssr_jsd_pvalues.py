"""
Paired gene-level permutation tests for the JSD results of ssr_composition_shift_stats.py.

Test 1 (change after optimisation): for each run and native target profile, the
  statistic is JSD(after, native) - JSD(before, native). Null: before/after labels
  are exchangeable within each gene (random per-gene swap).
Test 2 (model effect on identical genes): same genes optimised by the cognate vs the
  heterologous model; statistic is JSD(heterologous after, native of model species)
  - JSD(cognate after, native of model species). Null: the model label is
  exchangeable within each gene.

Two-sided p = (1 + #{|perm| >= |obs|}) / (1 + N_PERM); Holm correction over all tests.
Caveat: for the cognate runs the native profile is built from the very genes being
tested, so Test 1 against the own-species profile is circular and is reported but
should not be used as evidence.

Run with:
  python src/analysis/MSR_SSR_regular_shifted_analysis/scripts/ssr_jsd_pvalues.py
"""

import os
import json

import numpy as np

from ssr_composition_shift_stats import (
    RUN, OUT_DIR, WINDOW_SIZE, load_sequences, one_hot, jsd,
)

N_PERM = 20000
RNG = np.random.default_rng(1)
OUT_PATH = os.path.join(OUT_DIR, "ssr_jsd_pvalues.json")


def profile_from_counts(counts: np.ndarray) -> np.ndarray:
    """Rolling-window base frequencies from pooled (length, 4) counts (same as profile())."""
    csum = np.cumsum(np.vstack([np.zeros((1, 4)), counts]), axis=0)
    smoothed = csum[WINDOW_SIZE:] - csum[:-WINDOW_SIZE]
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def swap_test(a: np.ndarray, b: np.ndarray, native: np.ndarray) -> dict:
    """Paired permutation test of JSD(a, native) - JSD(b, native) over genes."""
    n = len(a)
    a_sum, b_sum = a.sum(axis=0), b.sum(axis=0)
    obs = jsd(profile_from_counts(a_sum), native) - jsd(profile_from_counts(b_sum), native)
    diff = a - b                                   # per-gene change if the labels are kept
    perm = np.empty(N_PERM)
    for i in range(N_PERM):
        flip = RNG.integers(0, 2, n).astype(bool)
        # genes with flip=True swap their two labels
        delta = diff[flip].sum(axis=0)
        perm[i] = (jsd(profile_from_counts(a_sum - delta), native)
                   - jsd(profile_from_counts(b_sum + delta), native))
    p = (1 + np.sum(np.abs(perm) >= abs(obs))) / (1 + N_PERM)
    return {"observed": float(obs), "p": float(p)}


def holm(pvals: list) -> list:
    order = np.argsort(pvals)
    adjusted = np.empty(len(pvals))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def main() -> None:
    runs = {key: load_sequences(run_id, "max") for key, run_id in RUN.items()}
    native_counts = {sp: one_hot([g["before"] for g in runs[(sp, sp)].values()]).sum(axis=0)
                     for sp in ("ara", "zea")}
    native = {sp: profile_from_counts(c) for sp, c in native_counts.items()}

    tests = []
    for (gene_sp, model_sp), genes in runs.items():
        ids = sorted(genes)
        before = one_hot([genes[i]["before"] for i in ids])
        after = one_hot([genes[i]["after"] for i in ids])
        for target in ("ara", "zea"):
            res = swap_test(after, before, native[target])
            res.update(test="change_after_vs_before", run=f"{gene_sp}_genes_{model_sp}_model",
                       target=target, circular=(target == gene_sp and gene_sp == model_sp)
                       or target == gene_sp)
            tests.append(res)

    for gene_sp in ("ara", "zea"):
        other = "zea" if gene_sp == "ara" else "ara"
        cog, het = runs[(gene_sp, gene_sp)], runs[(gene_sp, other)]
        ids = sorted(set(cog) & set(het))
        a = one_hot([het[i]["after"] for i in ids])
        b = one_hot([cog[i]["after"] for i in ids])
        # distance to the native profile of the heterologous model's species
        res = swap_test(a, b, native[other])
        res.update(test="heterologous_vs_cognate_model", run=f"{gene_sp}_genes",
                   target=other, circular=False)
        tests.append(res)

    for t, p_adj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = p_adj

    with open(OUT_PATH, "w") as f:
        json.dump({"n_perm": N_PERM, "tests": tests}, f, indent=2)

    print(f"{'test':32s} {'run':22s} {'target':6s} {'obs':>9s} {'p':>9s} {'p_holm':>9s}  note")
    for t in tests:
        print(f"{t['test']:32s} {t['run']:22s} {t['target']:6s} {t['observed']:+9.4f} "
              f"{t['p']:9.1e} {t['p_holm']:9.1e}  {'circular' if t['circular'] else ''}")
    print(f"Saved: {OUT_PATH}   (min possible p = {1 / (1 + N_PERM):.1e})")


if __name__ == "__main__":
    main()
