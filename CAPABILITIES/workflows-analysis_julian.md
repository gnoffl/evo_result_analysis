# src/workflows/analysis_julian/

Calculations behind supplementary figure S2 (`paper_plots/supplementary_plots_mpl.fig_s2`), reduced from Julian's SSR composition-shift analysis (his original scripts: git commit `3347152`). Inputs are the `all_mutated_sequences_<name>_gen4999.json` summaries in the ARC (`Evo_run_analysis/dataset/comparison_zea_ara/SSR_regular_extractionwindow/analysis_gernot/<name>/`).

## ssr_composition.py  [library]
Per gene, the max-fitness sequence of the final front; a species' "native" composition is the pooled composition of all its annotated genes (`native_genomes/`, from `extract_native_genomes.sh`).

- `WINDOW_SIZE = 31`.
- `load_sequences(path) -> Dict[gene_key, MutatedSequence]` — max-fitness entry of each gene's final front.
- `gc(seq) -> float` — GC fraction ignoring N.
- `one_hot(seqs) -> (n, L, 4)`; `profile_from_counts(counts) -> (L - 30, 4)` — rolling-window A/C/G/T frequencies of gene-pooled counts.
- `jsd(p, q) -> float` — mean per-window Jensen-Shannon divergence in bits.
- `jsd_before_after(before, after, native, n_boot, rng) -> {"before"|"after"|"delta": [value, ci_low, ci_high]}` — paired 95 % gene-bootstrap CIs.
- `load_native_sequences(path) -> (n_genes, length) uint8` — ASCII codes of an extract_sequences FASTA (one line per sequence).
- `base_counts(sequences) -> (length, 4)` — A/C/G/T counts summed over genes of `load_native_sequences` output.
- `jsd_null(native, native_profile, n_genes, n_draws, rng) -> float` — mean JSD to the native profile of `n_genes` native genes drawn without replacement (noise floor of panel D).

## extract_native_genomes.sh  [script]
Runs Evolution's `extract_sequences.py` (1000 extragenic, 500 intragenic, 20 bp N padding = 3020 bp, feature type `gene`) on all annotated genes of TAIR10 (Ensembl 52 GTF) and Zm-B73 NAM-5.0 (Ensembl 52 GTF) from `ARCs/genRE/assays/Gene_Data/dataset`. Writes `native_genomes/{arabidopsis,zea}_all_genes.fa` (gitignored). Run: `src/workflows/analysis_julian/extract_native_genomes.sh` (~40 s).

## check_against_julian.py  [script]
Runs Julian's original code from commit `3347152` on the same inputs and prints OK/FAIL per S2 number (GC means and JSD values exact; bootstrap CIs and noise floor within 1e-4). Run: `python -m workflows.analysis_julian.check_against_julian`.
