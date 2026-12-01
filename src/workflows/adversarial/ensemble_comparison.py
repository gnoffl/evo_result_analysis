"""Compare single-model and MSR-ensemble GOF/LOF optimizations.

1. half-max mutations and final fitness from the per-run ``stats_*.json``
2. spread of the 12 MSR models' predictions over all front entries
3. gap between the optimization objective and the held-out models, half ensemble vs single model

Needs ``reevaluate.py`` output (``adversarial_predictions.csv``) for every run in ``RUNS``.
"""
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import iqr, wilcoxon

from analysis.motives.analyze_peaks import save_figure
from workflows.adversarial.plot import get_prediction_columns, species_name
from workflows.adversarial.reevaluate import (
    CSV_FILE_NAME,
    DEFAULT_MODELS_FOLDER,
    DEFAULT_OUTPUT_ROOT,
    PREDICTION_COLUMN_PREFIX,
    build_output_folder,
)

ANALYSIS_ROOT = "/home/gernot/ARCitect/ARCs/dream/assays/Evo_run_analysis/dataset/GOF_LOF"
RUN_ROOT = "/home/gernot/ARCitect/ARCs/dream/assays/Evolution_runs/dataset/GOF_LOF"
OUTPUT_FOLDER = os.path.join(DEFAULT_OUTPUT_ROOT, "ensemble_comparison")
# analysis name (as used for stats_<name>.json) -> evolution run folder below RUN_ROOT
RUNS = {
    "GOF_single": "GOF/GOF_single_mutation_251009_121226_109368",
    "GOF_single_ensemble": "ensemble/GOF_single_mutation_ensemble_261104_125902_809782",
    "GOF_single_ensemble_half": "ensemble/GOF_single_mutation_ensemble_half_261104_154219_974868",
    "GOF_single_natural": "GOF/GOF_single_natural_260311_122228_299093",
    "GOF_single_natural_ensemble": "ensemble/GOF_single_natural_ensemble_261104_125902_777835",
    "GOF_single_natural_ensemble_half": "ensemble/GOF_single_natural_ensemble_half_261104_161549_987267",
    "LOF_single": "LOF/LOF_single_mutation_251020_180028_564570",
    "LOF_single_ensemble": "ensemble/LOF_single_mutation_ensemble_261104_125902_796675",
    "LOF_single_ensemble_half": "ensemble/LOF_single_mutation_ensemble_half_261104_171020_002225",
    "LOF_single_natural": "LOF/LOF_single_natural_260311_122613_033117",
    "LOF_single_natural_ensemble": "ensemble/LOF_single_natural_ensemble_261104_133154_540090",
    "LOF_single_natural_ensemble_half": "ensemble/LOF_single_natural_ensemble_half_261104_173249_961688",
}
SINGLE_MODEL_SPECIES = "A_thaliana"  # the model the single-model runs were optimized with


def load_stats(name: str) -> pd.DataFrame:
    """Per-gene start/final fitness and half-max mutations of one run, from its ``stats_<name>.json``."""
    subfolder = "ensemble" if "ensemble" in name else name[:3]
    with open(os.path.join(ANALYSIS_ROOT, subfolder, name, f"stats_{name}.json")) as stats_file:
        stats = pd.DataFrame.from_dict(json.load(stats_file), orient="index")
    return stats.assign(run=name)


def load_predictions(name: str) -> pd.DataFrame:
    """The 12-model re-evaluation table of one run."""
    folder = build_output_folder(DEFAULT_OUTPUT_ROOT, os.path.join(RUN_ROOT, RUNS[name]), DEFAULT_MODELS_FOLDER)
    return pd.read_csv(os.path.join(folder, CSV_FILE_NAME)).assign(run=name)


def add_spread(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add std, IQR and range over all model predictions of each front entry."""
    values = predictions[get_prediction_columns(predictions)]
    return predictions.assign(
        std=values.std(axis=1),
        iqr=iqr(values, axis=1),
        range=values.max(axis=1) - values.min(axis=1),
    )


def held_out_columns(optimization_model: str, prediction_columns: List[str]) -> List[str]:
    """Prediction columns of models used neither by this half-ensemble gene nor by the single-model runs."""
    used = set(optimization_model.split(";"))
    return [
        column for column in prediction_columns
        if column[len(PREDICTION_COLUMN_PREFIX):] not in used and species_name(column) != SINGLE_MODEL_SPECIES
    ]


def held_out_gaps(half: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    """|objective - median held-out prediction| per gene and mutation count present in both fronts.

    The held-out set of a gene is defined by the half-ensemble run and applied to both runs.
    """
    prediction_columns = get_prediction_columns(half)
    held_out = {
        gene_id: held_out_columns(str(optimization_model), prediction_columns)
        for gene_id, optimization_model in half.groupby("gene_id")["optimization_model"].first().items()
    }

    def gap(predictions: pd.DataFrame) -> pd.Series:
        held_out_median = predictions.apply(lambda row: row[held_out[row["gene_id"]]].median(), axis=1)
        return (predictions["original_fitness"] - held_out_median).abs()

    single = single.loc[single["gene_id"].isin(list(held_out))]
    return pd.merge(
        half.assign(gap=gap(half))[["gene_id", "mutation_count", "gap"]],
        single.assign(gap=gap(single))[["gene_id", "mutation_count", "gap"]],
        on=["gene_id", "mutation_count"],
        suffixes=("_half", "_single"),
    )


def per_gene_gap_test(gaps: pd.DataFrame) -> Dict[str, float]:
    """Paired Wilcoxon (half vs single) of the per-gene mean gap, raw and relative to the reference (count 0)."""
    reference = gaps[gaps["mutation_count"] == 0].set_index("gene_id")
    optimized = gaps[gaps["mutation_count"] > 0].groupby("gene_id")[["gap_half", "gap_single"]].mean()
    change = optimized - reference[["gap_half", "gap_single"]]
    result = {"n_genes": float(len(optimized))}
    for label, table in [("mean_gap", optimized), ("mean_gap_change", change)]:
        result[f"{label}_half_median"] = table["gap_half"].median()
        result[f"{label}_single_median"] = table["gap_single"].median()
        result[f"{label}_wilcoxon_p"] = wilcoxon(table["gap_half"], table["gap_single"]).pvalue
    return result


def plot_basic(stats: pd.DataFrame) -> None:
    """Boxplots of half-max mutations and final fitness per run, GOF and LOF in separate rows."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, direction in enumerate(["GOF", "LOF"]):
        names = [name for name in RUNS if name.startswith(direction)]
        for column, value in enumerate(["num_mutations_half_max_effect", "final_fitness"]):
            data = [stats.loc[stats["run"] == name, value].dropna() for name in names]
            axes[row, column].boxplot(data, labels=[name[4:] for name in names])
            axes[row, column].set_ylabel(f"{direction} {value}")
            axes[row, column].tick_params(axis="x", rotation=45)
    figure.tight_layout()
    save_figure(figure, "basic_stats", OUTPUT_FOLDER)


def plot_spread(spread: pd.DataFrame) -> None:
    """Median over genes of each spread measure vs mutation count, one line per run."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for row, direction in enumerate(["GOF", "LOF"]):
        for column, measure in enumerate(["std", "iqr", "range"]):
            for name in [name for name in RUNS if name.startswith(direction)]:
                curve = spread[spread["run"] == name].groupby("mutation_count")[measure].median()
                axes[row, column].plot(curve.index, curve.values, label=name[4:])
            axes[row, column].set_ylabel(f"{direction} {measure} over 12 models")
            axes[row, column].set_xlabel("mutation count")
    axes[0, 0].legend(fontsize=7)
    figure.tight_layout()
    save_figure(figure, "model_spread", OUTPUT_FOLDER)


def plot_gaps(all_gaps: Dict[str, pd.DataFrame]) -> None:
    """Held-out gap vs mutation count: per-gene lines (thin) and median (thick), half vs single."""
    figure, axes = plt.subplots(1, len(all_gaps), figsize=(5 * len(all_gaps), 4))
    for axis, (name, gaps) in zip(axes, all_gaps.items()):
        for suffix, color in [("half", "tab:orange"), ("single", "tab:blue")]:
            for _, gene in gaps.groupby("gene_id"):
                axis.plot(gene["mutation_count"], gene[f"gap_{suffix}"], color=color, alpha=0.2, linewidth=0.7)
            median = gaps.groupby("mutation_count")[f"gap_{suffix}"].median()
            axis.plot(median.index, median.values, color=color, linewidth=2, label=suffix)
        axis.set_title(name, fontsize=9)
        axis.set_xlabel("mutation count")
        axis.set_ylabel("|objective - median held-out prediction|")
    axes[0].legend()
    figure.tight_layout()
    save_figure(figure, "held_out_gap", OUTPUT_FOLDER)


def main() -> None:
    """Run all three comparisons and write tables and figures to ``OUTPUT_FOLDER``."""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    stats = pd.concat([load_stats(name) for name in RUNS])
    basic = stats.groupby("run")[["num_mutations_half_max_effect", "final_fitness"]].describe()
    basic.loc[list(RUNS)].to_csv(os.path.join(OUTPUT_FOLDER, "basic_stats.csv"))
    plot_basic(stats)

    predictions = {name: load_predictions(name) for name in RUNS}
    spread = pd.concat([add_spread(table) for table in predictions.values()])
    spread_summary = spread.groupby("run")[["std", "iqr", "range"]].median()
    spread_summary.loc[list(RUNS)].to_csv(os.path.join(OUTPUT_FOLDER, "model_spread.csv"))
    plot_spread(spread)

    all_gaps = {name: held_out_gaps(predictions[name], predictions[name.replace("_ensemble_half", "")])
                for name in RUNS if name.endswith("_half")}
    tests = pd.DataFrame({name: per_gene_gap_test(gaps) for name, gaps in all_gaps.items()}).T
    tests.to_csv(os.path.join(OUTPUT_FOLDER, "held_out_gap_tests.csv"))
    plot_gaps(all_gaps)
    print(basic.loc[list(RUNS)].round(3).to_string(), spread_summary.round(3).to_string(), tests.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
