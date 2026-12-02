# src/workflows/mutation_epistasis/

Are the mutations of an optimized sequence additive? For every gene of the GOF/LOF single-mutation runs (unconstrained `*_single` and VCF-constrained `*_single_natural`), the final front's most mutated sequence is taken from the analysis `all_mutated_sequences_<run>_gen19999.json`; each of its mutations alone, and every pair, is applied to the reference and scored by the optimization model (one batch per gene). `pairwise_epistasis.py` writes raw predictions only (`outputs/<run>/singles.csv`, `pairs.csv`); effects and epistasis of pair (a, b) = f(ref+a+b) − f(ref+a) − f(ref+b) + f(ref) are computed downstream by `summarize_epistasis.add_effects`, on the probability and the logit scale.

## pairwise_epistasis.py  [script]
Run (from `src/`): `python workflows/mutation_epistasis/pairwise_epistasis.py` — scores all four runs (~25 min on a laptop CPU), no arguments.

- `ANALYSIS_ROOT`, `MODEL_PATH`, `OUTPUT_ROOT` (module `outputs/`), `FINAL_GENERATION = 19999`, `PREDICT_BATCH_SIZE = 256`, `RUN_FILES` (run name → JSON path relative to the analysis root).
- `load_endpoints(json_path: str) -> Dict[str, MutatedSequence]` — per gene the entry of generation 19999 with most mutations; first (= front[0]) on ties. Uses `summarize_mutations.load_mutations_from_json`.
- `variant_mutation_sets(number_of_mutations: int) -> List[Tuple[int, ...]]` — reference, singles, `combinations(·, 2)` pairs, full endpoint, in that order.
- `encode_variants(reference: str, mutations, variant_sets) -> np.ndarray` — (n_variants, L, 4) one-hot batch built from one reference encoding.
- `build_tables(gene_name, endpoint: MutatedSequence, predictions: np.ndarray) -> (singles, pairs)` — predictions ordered as `variant_mutation_sets`; prediction columns only.
- `score_gene(model, gene_name, endpoint: MutatedSequence) -> (singles, pairs)`.
- `score_run(run_name, model) -> None` — writes the CSVs; prints max |endpoint prediction − stored fitness| as a check.

## summarize_epistasis.py  [script]
Run (from `src/`, after the scoring): `python workflows/mutation_epistasis/summarize_epistasis.py` →
- `outputs/summary_{probability,logit}.csv` (statistics as rows, runs as columns) + `outputs/epistasis_overview_{probability,logit}.png` (rows: single-effect histogram, epistasis histogram, per-gene sum of single effects vs endpoint effect, median |epistasis| by distance bin; one column per run).
- per run `outputs/<run>/genes_by_cooperativity_logit.csv` (all genes) and `top_cooperative_pairs_logit.csv` (top 50). Logit scale; cooperativity signed by optimization direction (+1 GOF, −1 LOF) so positive = helps the optimization.

- `DISTANCE_BINS = [0, 10, 30, 100, 300, 1000, 3020]`, `SINGLE_PREDICTION_COLUMNS`, `PAIR_PREDICTION_COLUMNS`, `PAIR_EFFECT_COLUMNS`, `NUMBER_OF_TOP_PAIRS = 50`, `Tables` = (singles, pairs).
- `load_tables(run_name: str) -> Tables` — `singles.csv` and `pairs.csv` of one run.
- `to_logit_scale(singles, pairs) -> Tables` — copies with all prediction columns as log(f/(1−f)). ⚠ float32 sigmoid saturates near 1 (max 0.9999999 → logit ≈ 16), so logits of saturated GOF endpoints are capped.
- `add_effects(singles, pairs) -> Tables` — copies with `single_effect`; `single_effect_a/b`, `pair_effect`, `epistasis` = pair effect − both single effects. ⚠ on the probability scale ~3% of `*_natural` pairs have |epistasis| < 2.4e-7, i.e. at the float32 resolution of the predictions; their sign is noise.
- `gene_additivity(singles: pd.DataFrame) -> pd.DataFrame` — per gene: sum of single effects, endpoint effect (endpoint − reference prediction), mutation count.
- `run_summary(singles, pairs) -> Dict[str, float]` — pooled medians of |single effect|, |epistasis|, epistasis, fraction epistasis > 0, per-gene endpoint effect and sum of single effects.
- `median_abs_epistasis_by_distance(pairs) -> pd.Series` — median |epistasis| per `DISTANCE_BINS` interval.
- `plot_overview(tables: Dict[str, Tables], output_path: str, title: str) -> None`.
- `rank_genes(singles, direction) -> pd.DataFrame` — `gene_additivity` + `cooperativity` = direction·(endpoint effect − sum of single effects), sorted descending.
- `top_pairs(pairs, direction) -> pd.DataFrame` — direction-signed single/pair effects and `cooperativity` = direction·epistasis (needs `add_effects` columns).
