# src/workflows/mutation_epistasis/

Are the mutations of an optimized sequence additive? For every gene of the GOF/LOF single-mutation runs (unconstrained `*_single` and VCF-constrained `*_single_natural`), the final front's most mutated sequence is taken from the analysis `all_mutated_sequences_<run>_gen19999.json`; each of its mutations alone, and every pair, is applied to the reference and scored by the optimization model (one batch per gene). Epistasis of pair (a, b) = f(ref+a+b) − f(ref+a) − f(ref+b) + f(ref), on the raw model-output scale. Writes `outputs/<run>/singles.csv` and `pairs.csv` (raw predictions kept, so other scales can be computed later).

## pairwise_epistasis.py  [script]
Run (from `src/`): `python workflows/mutation_epistasis/pairwise_epistasis.py --run {GOF_single,GOF_single_natural,LOF_single,LOF_single_natural} [--analysis-root DIR] [--model H5] [--output-root DIR] [--max-genes N]`. All four runs take ~25 min on a laptop CPU.

- `DEFAULT_ANALYSIS_ROOT`, `DEFAULT_MODEL_PATH`, `DEFAULT_OUTPUT_ROOT` (module `outputs/`), `FINAL_GENERATION = 19999`, `PREDICT_BATCH_SIZE = 256`, `RUN_FILES` (run name → JSON path relative to the analysis root).
- `load_final_fronts(json_path: str, generation: int = 19999) -> Dict[str, MutationsGene]` — loads only one generation (fast for the 86 MB multi-generation JSON).
- `endpoint_sequence(gene: MutationsGene, generation: int = 19999) -> MutatedSequence` — entry with most mutations; first (= front[0]) on ties.
- `variant_mutation_sets(number_of_mutations: int) -> List[Tuple[int, ...]]` — reference, singles, `combinations(·, 2)` pairs, full endpoint, in that order.
- `encode_variants(reference: str, mutations, variant_sets) -> np.ndarray` — (n_variants, L, 4) one-hot batch built from one reference encoding.
- `build_tables(gene_name, endpoint: MutatedSequence, predictions: np.ndarray) -> (singles, pairs)` — predictions ordered as `variant_mutation_sets`.
- `score_gene(model, gene_name, gene: MutationsGene) -> (singles, pairs)`.
- `run(run_name, analysis_root, model_path, output_root, max_genes) -> None` — prints max |endpoint prediction − stored fitness| as a check.

## summarize_epistasis.py  [script]
Run (from `src/`, after all four runs): `python workflows/mutation_epistasis/summarize_epistasis.py` → `outputs/summary_{probability,logit}.csv` + `outputs/epistasis_overview_{probability,logit}.png` (rows: single-effect histogram, epistasis histogram, per-gene sum of single effects vs endpoint effect, median |epistasis| by distance bin; one column per run).

- `DISTANCE_BINS = [0, 10, 30, 100, 300, 1000, 3020]`, `SINGLE_PREDICTION_COLUMNS`, `PAIR_PREDICTION_COLUMNS`.
- `to_logit_scale(singles, pairs) -> (singles, pairs)` — copies with all prediction columns as log(f/(1−f)), single effects and epistasis recomputed. ⚠ float32 sigmoid saturates near 1 (max 0.9999999 → logit ≈ 16), so logits of saturated GOF endpoints are capped.
- `gene_additivity(singles: pd.DataFrame) -> pd.DataFrame` — per gene: sum of single effects, endpoint effect (endpoint − reference prediction), mutation count.
- `run_summary(singles, pairs) -> Dict[str, float]` — pooled medians of |single effect|, |epistasis|, epistasis, fraction epistasis > 0, per-gene endpoint effect and sum of single effects.
- `median_abs_epistasis_by_distance(pairs) -> pd.Series` — median |epistasis| per `DISTANCE_BINS` interval.
- `plot_overview(tables: Dict[str, (singles, pairs)], output_path: str, title: str = "") -> None`.

## cooperative_candidates.py  [script]
Run (from `src/`): `python workflows/mutation_epistasis/cooperative_candidates.py` → per run `outputs/<run>/genes_by_cooperativity_logit.csv` (all genes) and `top_cooperative_pairs_logit.csv` (top 50). Logit scale; cooperativity signed by optimization direction so positive = helps the optimization.

- `NUMBER_OF_TOP_PAIRS = 50`.
- `optimization_direction(run_name: str) -> int` — +1 GOF, −1 LOF.
- `rank_genes(singles, direction) -> pd.DataFrame` — `gene_additivity` + `endpoint_to_sum_ratio` + `cooperativity` = direction·(endpoint effect − sum of single effects), sorted descending.
- `top_pairs(pairs, direction, number_of_pairs=50) -> pd.DataFrame` — direction-signed single/pair effects and `cooperativity` = direction·epistasis.
