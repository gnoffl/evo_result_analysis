"""Effects, epistasis, simple statistics and an overview figure per run, on the probability and the logit scale,
plus the most cooperative genes and pairs on the logit scale.

Effect of a variant = its prediction - reference prediction. Epistasis of a pair (a, b) =
pair effect - single effect a - single effect b = f(ref + a + b) - f(ref + a) - f(ref + b) + f(ref),
i.e. 0 if the two effects are additive.
Cooperativity is signed by the optimization direction (+1 GOF, -1 LOF), so positive = helps the optimization:
gene cooperativity = direction * (endpoint effect - sum of single effects), pair cooperativity = direction * epistasis.
"""

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from scipy.special import logit

from workflows.mutation_epistasis.pairwise_epistasis import OUTPUT_ROOT, RUN_FILES

DISTANCE_BINS = [0, 10, 30, 100, 300, 1000, 3020]
SINGLE_PREDICTION_COLUMNS = ["reference_prediction", "single_prediction", "endpoint_prediction"]
PAIR_PREDICTION_COLUMNS = ["reference_prediction", "single_prediction_a", "single_prediction_b", "pair_prediction"]
PAIR_EFFECT_COLUMNS = ["single_effect_a", "single_effect_b", "pair_effect"]
NUMBER_OF_TOP_PAIRS = 50

Tables = Tuple[pd.DataFrame, pd.DataFrame]  # (singles, pairs) as written by pairwise_epistasis.py


def load_tables(run_name: str) -> Tables:
    """singles.csv and pairs.csv of one run."""
    run_folder = os.path.join(OUTPUT_ROOT, run_name)
    return pd.read_csv(os.path.join(run_folder, "singles.csv")), pd.read_csv(os.path.join(run_folder, "pairs.csv"))


def to_logit_scale(singles: pd.DataFrame, pairs: pd.DataFrame) -> Tables:
    """Copies of both tables with all prediction columns as log(f / (1 - f))."""
    singles, pairs = singles.copy(), pairs.copy()
    singles[SINGLE_PREDICTION_COLUMNS] = logit(singles[SINGLE_PREDICTION_COLUMNS])
    pairs[PAIR_PREDICTION_COLUMNS] = logit(pairs[PAIR_PREDICTION_COLUMNS])
    return singles, pairs


def add_effects(singles: pd.DataFrame, pairs: pd.DataFrame) -> Tables:
    """Copies of both tables with effects (prediction - reference prediction) and pair epistasis added."""
    singles, pairs = singles.copy(), pairs.copy()
    singles["single_effect"] = singles["single_prediction"] - singles["reference_prediction"]
    pairs["single_effect_a"] = pairs["single_prediction_a"] - pairs["reference_prediction"]
    pairs["single_effect_b"] = pairs["single_prediction_b"] - pairs["reference_prediction"]
    pairs["pair_effect"] = pairs["pair_prediction"] - pairs["reference_prediction"]
    pairs["epistasis"] = pairs["pair_effect"] - pairs["single_effect_a"] - pairs["single_effect_b"]
    return singles, pairs


def gene_additivity(singles: pd.DataFrame) -> pd.DataFrame:
    """Per gene: sum of single effects vs. actual endpoint effect (endpoint - reference prediction)."""
    genes = pd.DataFrame(singles.groupby("gene").agg(
        sum_of_single_effects=("single_effect", "sum"),
        reference_prediction=("reference_prediction", "first"),
        endpoint_prediction=("endpoint_prediction", "first"),
        number_of_mutations=("single_effect", "size"),
    ))
    genes["endpoint_effect"] = genes["endpoint_prediction"] - genes["reference_prediction"]
    return genes


def run_summary(singles: pd.DataFrame, pairs: pd.DataFrame) -> Dict[str, float]:
    """Pooled summary statistics of one run."""
    genes = gene_additivity(singles)
    return {
        "genes": len(genes),
        "pairs": len(pairs),
        "median_abs_single_effect": float(singles["single_effect"].abs().median()),
        "median_abs_epistasis": float(pairs["epistasis"].abs().median()),
        "median_epistasis": float(pairs["epistasis"].median()),
        "fraction_epistasis_positive": float((pairs["epistasis"] > 0).mean()),
        "median_endpoint_effect": float(genes["endpoint_effect"].median()),
        "median_sum_of_single_effects": float(genes["sum_of_single_effects"].median()),
    }


def median_abs_epistasis_by_distance(pairs: pd.DataFrame) -> pd.Series:
    """Median |epistasis| per distance bin (bp between the two mutations)."""
    bins = pd.cut(pairs["distance"], DISTANCE_BINS)
    return pd.Series(pairs["epistasis"].abs().groupby(bins, observed=False).median())


def plot_overview(tables: Dict[str, Tables], output_path: str, title: str) -> None:
    """Grid of four rows (single effects, epistasis, additivity per gene, |epistasis| vs. distance) x runs."""
    figure, axes = plt.subplots(4, len(tables), figsize=(4 * len(tables), 14), squeeze=False)
    figure.suptitle(title)
    for column, (run_name, (singles, pairs)) in enumerate(tables.items()):
        single_axis, epistasis_axis, additivity_axis, distance_axis = axes[:, column]

        single_axis.hist(singles["single_effect"], bins=100, log=True)
        single_axis.set(title=run_name, xlabel="single effect f(ref+a) - f(ref)", ylabel="mutations")

        epistasis_axis.hist(pairs["epistasis"], bins=100, log=True)
        epistasis_axis.set(xlabel="epistasis", ylabel="pairs")

        genes = gene_additivity(singles)
        additivity_axis.scatter(genes["sum_of_single_effects"], genes["endpoint_effect"], s=8)
        additivity_axis.axline((0, 0), slope=1, color="grey", linestyle="--", linewidth=1)
        additivity_axis.set(xlabel="sum of single effects", ylabel="endpoint effect (per gene)")

        by_distance = median_abs_epistasis_by_distance(pairs)
        distance_axis.plot([str(interval) for interval in by_distance.index], by_distance.values, marker="o")
        distance_axis.tick_params(axis="x", labelrotation=45)
        distance_axis.set(xlabel="distance between mutations (bp)", ylabel="median |epistasis|")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def rank_genes(singles: pd.DataFrame, direction: int) -> pd.DataFrame:
    """All genes of gene_additivity, sorted by descending gene cooperativity."""
    genes = gene_additivity(singles)
    genes["cooperativity"] = direction * (genes["endpoint_effect"] - genes["sum_of_single_effects"])
    return genes.sort_values("cooperativity", ascending=False)


def top_pairs(pairs: pd.DataFrame, direction: int) -> pd.DataFrame:
    """The NUMBER_OF_TOP_PAIRS most cooperative pairs, with single and pair effects signed by the direction."""
    signed = pairs[["gene", "position_a", "position_b", "distance"]].copy()
    signed[PAIR_EFFECT_COLUMNS] = direction * pairs[PAIR_EFFECT_COLUMNS]
    signed["cooperativity"] = direction * pairs["epistasis"]
    return pd.DataFrame(signed).nlargest(NUMBER_OF_TOP_PAIRS, "cooperativity")


def main() -> None:
    raw_tables = {run_name: load_tables(run_name) for run_name in RUN_FILES}
    tables_per_scale = {
        "probability": {run_name: add_effects(*tables) for run_name, tables in raw_tables.items()},
        "logit": {run_name: add_effects(*to_logit_scale(*tables)) for run_name, tables in raw_tables.items()},
    }
    for scale, scale_tables in tables_per_scale.items():
        summary = pd.DataFrame({run_name: run_summary(*run_tables) for run_name, run_tables in scale_tables.items()})
        summary.to_csv(os.path.join(OUTPUT_ROOT, f"summary_{scale}.csv"))
        with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
            print(f"--- {scale} scale ---\n{summary.to_string()}")
        plot_overview(scale_tables, os.path.join(OUTPUT_ROOT, f"epistasis_overview_{scale}.png"), f"{scale} scale")

    for run_name, (singles, pairs) in tables_per_scale["logit"].items():
        direction = 1 if run_name.startswith("GOF") else -1
        run_folder = os.path.join(OUTPUT_ROOT, run_name)
        rank_genes(singles, direction).to_csv(os.path.join(run_folder, "genes_by_cooperativity_logit.csv"))
        top_pairs(pairs, direction).to_csv(os.path.join(run_folder, "top_cooperative_pairs_logit.csv"), index=False)


if __name__ == "__main__":
    main()
