# src/workflows/analysis_julian/

Calculations behind supplementary figure S5 (`paper_plots/supplementary_plots_mpl.fig_s5`), reduced from Julian's SSR composition-shift analysis (his original scripts: git commit `3347152`). Inputs are the `all_mutated_sequences_<name>_gen4999.json` summaries in the ARC (`Evo_run_analysis/dataset/comparison_zea_ara/SSR_regular_extractionwindow/analysis_gernot/<name>/`).

## ssr_composition.py  [library]
Per gene, the max-fitness sequence of the final front; a species' "native" composition is the pooled composition of its unmutated genes.

- `WINDOW_SIZE = 31`.
- `load_sequences(path) -> Dict[gene_key, MutatedSequence]` — max-fitness entry of each gene's final front.
- `gc(seq) -> float` — GC fraction ignoring N.
- `one_hot(seqs) -> (n, L, 4)`; `profile_from_counts(counts) -> (L - 30, 4)` — rolling-window A/C/G/T frequencies of gene-pooled counts.
- `jsd(p, q) -> float` — mean per-window Jensen-Shannon divergence in bits.
- `jsd_before_after(before, after, native, n_boot, rng) -> {"before"|"after"|"delta": [value, ci_low, ci_high]}` — paired 95 % gene-bootstrap CIs.
- `jsd_noise_floor(native_one_hot, n_splits, rng) -> float` — mean JSD between random halves of a gene set.

## check_against_julian.py  [script]
Runs Julian's original code from commit `3347152` on the same inputs and prints OK/FAIL per S5 number (GC means and JSD values exact; bootstrap CIs and noise floor within 1e-4). Run: `python -m workflows.analysis_julian.check_against_julian`.
