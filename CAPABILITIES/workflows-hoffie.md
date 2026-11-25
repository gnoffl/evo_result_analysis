# src/workflows/hoffie/

Collaboration workflow (Hoffie lab, maize/Ubi1 plasmid constructs): post-processing of EA pareto-front FASTAs into lab-ready sequences — keep reference/max-mutation/chimeric variants, strip restriction sites, splice optimised promoters into the pIK74 plasmid — plus SSR-vs-MSR prediction comparisons and a check of lab-introduced mutations. Mostly hard-coded one-off scripts run as `__main__`; inputs live in `data/` (GOF_LOF pareto-front FASTAs, `ubi/`, `zea/`, `restriction_sites.fa`, pIK74 GenBank), outputs written back into `data/` or `mutation_assessment/`. Pareto-front FASTA headers follow `<run>__<chr>_<gene>_gene:<start>-<end>_<ts>_fitness_<pred>_mutations_<NNN>[_<v>]`.

## compare_predictions_SSR_MSR.py  [script | library]
Re-predict GOF/LOF pareto-front FASTA records (`data/GOF_LOF/*.fa`) with a hard-coded maize SSR model (`Zmay_S0X0...ssr...h5`, also applied to the Arabidopsis AT* genes) and compare to the MSR fitness stored in the header; uses `deepCRE.utils.one_hot_encode`. Run directly (main plots 6 hard-coded AT genes for `GOF_single` runs). `parse_single_name` is imported by `select_best_candidate_and_merge_into_plasmid.py`.

- `plot_single_gene_scatter(ssr_predictions: np.ndarray, msr_predictions: np.ndarray, gene_name: str, output_path: str, mutations: List[int])` — scatter SSR and MSR prediction vs. mutation count; saves `{gene_name}_ssr_msr_comparison.png` (opens a new figure each call, never closed).
- `plot_single_gene_diff(ssr_predictions: np.ndarray, msr_predictions: np.ndarray, gene_name: str, output_path: str, mutations: List[int])` — scatter SSR−MSR vs. mutation count; saves `{gene_name}_ssr_msr_difference.png`.
- `plot_single_run(data: pd.DataFrame, output_path: str)` — both plots per `Base_Name` (cols `Base_Name, SSR_Predictions, MSR_Predictions, Mutations`).
- `plot_goi_pareto_comparison(genes_of_interest: List[str], output_path: str, runs_of_interest: List[str])` — for `data/GOF_LOF` FASTAs whose name contains a run substring: parse, SSR-predict, plot per gene.
- `parse_single_name(name: str) -> Tuple[str, float, int]` — parse a pareto FASTA header into (base_name, fitness, n_mutations); handles optional trailing version suffix. Note returned base_name still ends in `_fitness`.
- `parse_fasta(fasta_path: str, genes: List[str]) -> Tuple[List[float], List[str], List[int], List[str]]` — (header fitnesses, sequences, mutation counts, base names) for records whose name contains any of `genes` (all records if `genes` empty).
- `compare_predictions(genes: List[str])` — SSR-predict all `data/GOF_LOF` records in 512-chunks, print min/max/mean of SSR−MSR and log(SSR/MSR).

## create_filtered_sequences.py  [script]
**[broken]** imports `get_sequences_without_restriction_sites` from `analysis.candidate_selection`, which does not exist (function lives in `workflows/candidate_selection.py`) — module fails at import. CLI: `-d/--data-dir` (default `./data`), `-c/--create_chimeras`, `-r/--remove_restriction_sites` with `-s/--sequence_path` and `-rp/--restriction_site_path`.

- `extract_gene_and_mutation_count(header)` — regex gene id (`__<single digit>_<gene>_gene`) and `mutations_(\d+)` from a pareto header; (None, None) if no match.
- `group_by_gene(fasta)` — pyfaidx Fasta -> {gene: [(n_mutations, header, seq), ...]} sorted by mutation count, first record per (gene, count) kept.
- `create_chimeric_sequence(ref_seq, max_seq)` — first half of `max_seq` + second half of `ref_seq` (split at len//2).
- `create_filtered_file(input_file, output_file)` — per gene write reference (0 mutations), max-mutation, and chimeric (`mutations_chimeric_NNN`) record, 80-char lines; genes without a 0-mutation record skipped.
- `filter_restriction_sites(sequence_path: str, restriction_site_path: str) -> None` — for a file or every .fa/.fasta in a dir, write `*_no_restriction_sites.fa` via `get_sequences_without_restriction_sites`.
- `create_chimeras(data_dir: Path)` — run `create_filtered_file` on every `*.fa` in `data_dir` -> `<stem>_filtered.fa`.

## select_best_candidate_and_merge_into_plasmid.py  [one-off]
Hard-coded: sum |front[0] − front[-1]| fitness per Ubi transcript (T01–T03) over `data/ubi/run_results/*`, and splice optimised promoters (trailing N stripped) into pIK74 (`data/{ubi,zea}/pIK74.fa`, record `PLASMID`, replacing bp 1900:3302 resp. 1900:3890) to write `merged_plasmids.fa`. Imports `parse_single_name` but never uses it.

## visualizations.py  [one-off]
Three bar plots of hard-coded predicted expression values: Ubi1 T03 runs; Zm00001eb002590 (the "ZmEXPA6" target as optimized; saved as `ZmEXPA6_optimization_results.png`); Zm00001eb002580 (actual ZmEXPA6, reference + corrected natural only, `Zm00001eb002580_optimization_results.png`). The first two show unconstrained, natural with the wrong variants (Feb 2026, hatched) and corrected natural (Nov 2026 rerun, `evolution_run_results/Collabs/Hoffie/corrected`), saved into `data/ubi/` and `data/zea/`.

## mutation_assessment/assess_mutations.py  [script]
One-off check whether mutations found by the lab (poly-C insertion) change Zmay SSR deepCRE predictions: rebuilds the 3020 bp input (first 1500 bp of the optimised T03 `_mutations_045` record + bp 1500: of `T03_full_ref.fasta`), predicts original vs. lab variant, writes CSV + bar plot. Uses `evolution.sequences.one_hot_encode`. Run directly; `--plot-only` re-plots from `prediction_results.csv`. Tests: `test/workflows/hoffie/test_assess_mutations.py`.

- `MODEL_PATH`, `SEQ_DIR`, `BACKGROUND_PATH`, `OUT_CSV`, `OUTPUT_PATH`, `PLOT_OUTPUT_DIR` — hard-coded paths (Zmay SSR .h5, `data/ubi/sequences`, outputs in `mutation_assessment/`).
- `CONDITIONS` — condition -> (pareto FASTA filename, 5' flank of poly-C run or None).
- `get_t03_seq(fasta_file: str) -> str` — uppercase sequence of the first `_T03_` header ending `mutations_045` in `SEQ_DIR/fasta_file`.
- `insert_poly_c(promoter: str, flank: str) -> str` — insert one C right after the first occurrence of `flank`, truncate to 1500 bp.
- `save_generated_sequences(names: List[str], variants: List[str], seqs: List[str]) -> None` — write `>{name}_{variant}` FASTA to `OUTPUT_PATH`.
- `load_prediction_results(csv_path: str) -> pd.DataFrame` — `pd.read_csv` wrapper.
- `save_figure(fig: plt.Figure, filename: str, output_dir: str, fmt: str = "png") -> None` — save at dpi 150 (duplicate of other `save_figure`s).
- `plot_prediction_comparison(df: pd.DataFrame, output_dir: str, fmt: str = "png") -> None` — grouped original vs. lab_variant bars per hard-coded condition list, value and Δ annotations; saves `prediction_comparison.{fmt}`.

## zm00001eb002590_identity/  [one-off]
Investigation of what the Hoffie "ZmEXPA6" target Zm00001eb002590 is; findings and run order in its `README.md`. Shell scripts `download_sources.sh` (MaizeGDB/UniProt/Ensembl/NCBI files -> `downloads/`, gitignored, with retrieval log), `inspect_annotations.sh`, `search_swissprot.sh` (DIAMOND), `download_hit_cds.sh` and `search_six_frame.sh` (six-frame DIAMOND blastx of the locus). Tests: `test/workflows/hoffie/test_{characterize_locus,paper_protein_match,map_cdnas,six_frame_orfs}.py`.

- `characterize_locus.splice(chromosome: str, exons: List[Interval], strand: str, offset: int = 1) -> str` — join 1-based inclusive exons in transcript orientation.
- `characterize_locus.overlap_bp(first: List[Interval], second: List[Interval]) -> int` — positions covered by both interval lists.
- `characterize_locus.locate_blocks(region: str, window: str, offset: int) -> List[Tuple[int, int, str]]` — genome coords/strand of each N-separated block of an extracted window (exact match, asserts uniqueness).
- `characterize_locus.read_fasta(path: str) -> Dict[str, str]` — plain/gzipped FASTA, keyed by first header word.
- `paper_protein_match.elemental_formula(protein: str) -> Dict[str, int]` / `average_mass(formula) -> float` — CHNOS composition and average mass of a linear peptide.
- `map_cdnas.exact_blocks(cdna, region, offset, seed=25)` — greedy exact-seed blocks of a cDNA on either strand (no spliced aligner installed); `map_cdnas.splice_sites(region, offset, blocks)` — all boundary-equivalent donor...acceptor dinucleotides per gap.
- `strand_mapping/` — strand-specific RNA-seq (HISAT2) and small RNA (Bowtie) mapping of SRR4237219/SRR4237227 for the locus; numbered shell scripts `01`-`05` take `config.sh` (server paths, Grid Engine `qsub` headers), and `run_all.sh` runs them in sequence as one job; `05` runs `locus_tables.py` (stdlib + samtools via subprocess), which writes tables to `$WORK/locus`. `locus_tables` helpers: `tag_value(fields, tag)` (optional SAM tag), `window_gtf_lines(gtf_path, chrom, start, end)`, `feature_intervals(gtf_lines, feature, gene_id) -> List[Interval]` (merged, 1-based), `write_bed`, `read1_rna_strand(flag)` (dUTP rule), `strand_check_counts(records)`, `srna_row(fields)`, `read_length_counts(fastq_gz)`. `plot_locus.load_gene_models(gtf_path) -> pd.DataFrame` (exon/CDS rows with `transcript_id`), `plot_locus.srna_coverage(srna, start, end) -> pd.DataFrame` (per-position alignments, columns `+`/`-`), `plot_locus.srna_length_counts(srna) -> pd.DataFrame`, `plot_locus.plot_locus(locus_dir, output_path)`, `plot_locus.plot_rnaseq_zoom(locus_dir, output_path, start, end)` (gene models + mirrored per-strand RNA-seq depth in a sub-window; CLI: pass start end as 3rd/4th args). Tests: `test/workflows/hoffie/test_{plot_locus,locus_tables}.py`.
- `six_frame_orfs.frame_orfs(sequence: str, frame: int, min_codons: int) -> List[Orf]` — ATG..stop ORFs in one frame; `six_frame_orfs.stop_count(sequence, frame) -> int`; `six_frame_orfs.to_genome(start, end, strand, locus_start, locus_length)` — strand-sequence interval to 1-based genome coords.
