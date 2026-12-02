"""Model predictions for the single and pairwise endpoint mutations of the GOF/LOF single-mutation runs.

For every gene, the maximally mutated sequence of the final Pareto front is taken. Each of its
mutations is placed alone on the reference, and every pair of them likewise; all variants of one
gene are scored by the optimization model in one batch. Effects and epistasis are computed from
these predictions in summarize_epistasis.py.
"""

import os
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from evolution.load_models import get_model_loader
from evolution.sequences import one_hot_encode
from tqdm import tqdm

from analysis.mutations.summarize_mutations import MutatedSequence, load_mutations_from_json

ANALYSIS_ROOT = "/home/gernot/ARCitect/ARCs/dream/assays/Evo_run_analysis/dataset/GOF_LOF"
MODEL_PATH = (
    "/home/gernot/Code/PhD_Code/Evolution/models/MSR_atha_bvul_bole_csat_cqui_ccum_dcar_gmax_osat_slyc_"
    "sbic_zmay_M0X0.75dP7K25f_A_thaliana_msr_train_models_250705_070641.h5"
)
OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FINAL_GENERATION = 19999
PREDICT_BATCH_SIZE = 256
# "single" = unconstrained (*_single_mutation_* run dirs), "single_natural" = constrained to VCF positions.
RUN_FILES = {
    "GOF_single": "GOF/GOF_single/all_mutated_sequences_GOF_single_gen19999.json",
    "GOF_single_natural": "GOF/GOF_single_natural/all_mutated_sequences_GOF_single_natural_gen19999.json",
    "LOF_single": "LOF/LOF_single/all_mutated_sequences_LOF_single_gen19999.json",
    "LOF_single_natural": "LOF/LOF_single_natural/all_mutated_sequences_LOF_single_natural_gen19999.json",
}

Mutation = Tuple[int, str, str]


def load_endpoints(json_path: str) -> Dict[str, MutatedSequence]:
    """Most mutated entry of every gene's final front (the first one, i.e. front[0], on ties)."""
    genes = load_mutations_from_json(json_path)
    return {
        gene_name: max(gene.generation_dict[FINAL_GENERATION], key=MutatedSequence.get_mutation_number)
        for gene_name, gene in genes.items()
    }


def variant_mutation_sets(number_of_mutations: int) -> List[Tuple[int, ...]]:
    """Mutation index sets in scoring order: reference, all singles, all pairs, full endpoint."""
    indices = range(number_of_mutations)
    return [()] + [(index,) for index in indices] + list(combinations(indices, 2)) + [tuple(indices)]


def encode_variants(reference: str, mutations: List[Mutation], variant_sets: List[Tuple[int, ...]]) -> np.ndarray:
    """One-hot batch of shape (len(variant_sets), len(reference), 4), each with its mutation set applied."""
    reference_encoded = one_hot_encode(reference)
    alternative_rows = one_hot_encode("".join(alternative for _, _, alternative in mutations))
    batch = np.repeat(reference_encoded[np.newaxis], len(variant_sets), axis=0)
    for variant_index, mutation_indices in enumerate(variant_sets):
        for mutation_index in mutation_indices:
            batch[variant_index, mutations[mutation_index][0]] = alternative_rows[mutation_index]
    return batch


def build_tables(
    gene_name: str, endpoint: MutatedSequence, predictions: np.ndarray
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split predictions (ordered as variant_mutation_sets) into a singles and a pairs table."""
    mutations = endpoint.mutations
    number_of_mutations = len(mutations)
    reference_prediction = predictions[0]
    single_predictions = predictions[1 : number_of_mutations + 1]
    positions = np.array([position for position, _, _ in mutations])

    singles = pd.DataFrame({
        "gene": gene_name,
        "position": positions,
        "reference_base": [reference for _, reference, _ in mutations],
        "alternative_base": [alternative for _, _, alternative in mutations],
        "reference_prediction": reference_prediction,
        "single_prediction": single_predictions,
        "endpoint_prediction": predictions[-1],
        "stored_endpoint_fitness": endpoint.fitness,
    })

    # same order as combinations(range(number_of_mutations), 2) in variant_mutation_sets
    index_a, index_b = np.triu_indices(number_of_mutations, k=1)
    pairs = pd.DataFrame({
        "gene": gene_name,
        "position_a": positions[index_a],
        "position_b": positions[index_b],
        "distance": positions[index_b] - positions[index_a],
        "reference_prediction": reference_prediction,
        "single_prediction_a": single_predictions[index_a],
        "single_prediction_b": single_predictions[index_b],
        "pair_prediction": predictions[number_of_mutations + 1 : -1],
    })
    return singles, pairs


def score_gene(model, gene_name: str, endpoint: MutatedSequence) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score reference, singles, pairs and endpoint of one gene in a single batch."""
    variant_sets = variant_mutation_sets(len(endpoint.mutations))
    batch = encode_variants(endpoint.reference_sequence, endpoint.mutations, variant_sets)
    predictions = np.asarray(model.predict(batch, batch_size=PREDICT_BATCH_SIZE, verbose=0)).reshape(len(batch))
    return build_tables(gene_name, endpoint, predictions)


def score_run(run_name: str, model) -> None:
    """Score all genes of one run and write singles.csv and pairs.csv to OUTPUT_ROOT/<run_name>/."""
    endpoints = load_endpoints(os.path.join(ANALYSIS_ROOT, RUN_FILES[run_name]))
    singles_tables, pairs_tables = zip(*[
        score_gene(model, gene_name, endpoints[gene_name]) for gene_name in tqdm(sorted(endpoints), desc=run_name)
    ])
    singles = pd.concat(singles_tables, ignore_index=True)
    pairs = pd.concat(pairs_tables, ignore_index=True)

    output_folder = os.path.join(OUTPUT_ROOT, run_name)
    os.makedirs(output_folder, exist_ok=True)
    singles.to_csv(os.path.join(output_folder, "singles.csv"), index=False)
    pairs.to_csv(os.path.join(output_folder, "pairs.csv"), index=False)

    gene_rows = singles.drop_duplicates("gene")
    deviation = (gene_rows["endpoint_prediction"] - gene_rows["stored_endpoint_fitness"]).abs().max()
    print(f"{run_name}: {len(endpoints)} genes, {len(singles)} singles, {len(pairs)} pairs -> {output_folder}")
    print(f"max |endpoint prediction - stored fitness| = {deviation:.2e}")


def main() -> None:
    model = get_model_loader("tensorflow")(MODEL_PATH)
    for run_name in RUN_FILES:
        score_run(run_name, model)


if __name__ == "__main__":
    main()
