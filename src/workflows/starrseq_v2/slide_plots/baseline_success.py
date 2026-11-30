"""Bar plot of the mean prediction before and after optimisation for the STARR-seq v2 baseline runs."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN_OVERVIEW = os.path.join(os.path.dirname(__file__), "..", "selection", "output", "run_overview.csv")
OUTPUT = os.path.join(os.path.dirname(__file__), "output")
SPECIES_LABELS = {"arabidopsis": "A. thaliana", "ntab": "N. tabacum"}


def summarize(run_overview: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of start and final fitness of the baseline runs per direction and species."""
    baseline = run_overview[run_overview["group"] == "baseline"]
    return baseline.groupby(["direction", "species"]).agg(
        n_runs=("start_fitness", "size"),
        before_mean=("start_fitness", "mean"),
        before_sd=("start_fitness", "std"),
        after_mean=("final_fitness", "mean"),
        after_sd=("final_fitness", "std"),
    ).reset_index()


def plot_summary(summary: pd.DataFrame, output_path: str) -> None:
    """Grouped bars (before vs after, mean ± SD) per direction × species."""
    positions = np.arange(len(summary))
    width = 0.38
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.bar(positions - width / 2, summary["before_mean"], width, yerr=summary["before_sd"],
           color="#b0b0b0", label="before (unmutated)", capsize=3)
    ax.bar(positions + width / 2, summary["after_mean"], width, yerr=summary["after_sd"],
           color="#2a6fbb", label="after optimisation", capsize=3)
    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"{direction}\n{SPECIES_LABELS[species]}"
        for direction, species, n_runs in zip(summary["direction"], summary["species"], summary["n_runs"])
    ])
    ax.set_ylim(0, 1)
    ax.set_ylabel("predicted probability (mean ± SD)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Write the summary CSV and the PNG to OUTPUT."""
    summary = summarize(pd.read_csv(RUN_OVERVIEW))
    os.makedirs(OUTPUT, exist_ok=True)
    summary.to_csv(os.path.join(OUTPUT, "baseline_success_summary.csv"), index=False)
    plot_summary(summary, os.path.join(OUTPUT, "baseline_success.png"))


if __name__ == "__main__":
    main()
