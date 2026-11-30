import os
import tempfile

import pandas as pd

from workflows.starrseq_v2.slide_plots.baseline_success import plot_summary, summarize


def make_overview() -> pd.DataFrame:
    return pd.DataFrame({
        "group": ["baseline", "baseline", "baseline", "arms"],
        "direction": ["maximize", "maximize", "minimize", "maximize"],
        "species": ["ntab"] * 4,
        "start_fitness": [0.1, 0.3, 0.2, 0.5],
        "final_fitness": [0.8, 0.9, 0.05, 0.6],
    })


def test_summarize_uses_only_baseline_runs() -> None:
    summary = summarize(make_overview()).set_index("direction")
    assert summary.loc["maximize", "n_runs"] == 2
    assert abs(summary.loc["maximize", "before_mean"] - 0.2) < 1e-12
    assert abs(summary.loc["maximize", "after_mean"] - 0.85) < 1e-12
    assert summary.loc["minimize", "n_runs"] == 1


def test_plot_summary_writes_png() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "plot.png")
        plot_summary(summarize(make_overview()), path)
        assert os.path.exists(path)
