"""
JSD between the per-position A/C/G/T profile of the genes and the native profile of
A. thaliana / Z. mays, restricted to the 1000-1500 window (5' gene body), with 95%
gene-level bootstrap confidence intervals.

Profiles use the same 31 bp rolling window as the figures; only windows lying fully
inside [WIN_START, WIN_END) enter the mean JSD. Bootstrap: genes are resampled with
replacement; the native set of the *other* species is resampled independently, for
the own species the native set is the resampled "before" set itself (so JSD(before,
own native) is 0 by construction and the own-species "after" value is circular).

Run with:
  python src/analysis/MSR_SSR_regular_shifted_analysis/scripts/ssr_jsd_window.py
"""

import os
import sys
import json

import numpy as np

from ssr_composition_shift_stats import RUN, OUT_DIR, WINDOW_SIZE, SEQUENCE_LENGTH, load_sequences, one_hot, jsd
from ssr_jsd_pvalues import profile_from_counts

# optional command line: ssr_jsd_window.py <start> <end>   (default 1000 1500, whole window: 0 3020)
WIN_START, WIN_END = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (1000, 1500)
N_BOOT = 5000
RNG = np.random.default_rng(2)
OUT_PATH = os.path.join(OUT_DIR, f"ssr_jsd_window_{WIN_START}_{WIN_END}.json")

# profile row i covers positions i .. i+WINDOW_SIZE-1
ROWS = slice(WIN_START, WIN_END - WINDOW_SIZE + 1)


def window_jsd(count_a: np.ndarray, count_b: np.ndarray) -> float:
    return jsd(profile_from_counts(count_a)[ROWS], profile_from_counts(count_b)[ROWS])


def ci(values) -> list:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    runs = {key: load_sequences(run_id, "max") for key, run_id in RUN.items()}
    # per-gene counts, restricted to the region that the window profile touches
    native_oh = {sp: one_hot([g["before"] for g in runs[(sp, sp)].values()]) for sp in ("ara", "zea")}

    # noise floor: two random halves of the same native set
    floor = {}
    for sp, oh in native_oh.items():
        vals = []
        for _ in range(500):
            idx = RNG.permutation(len(oh))
            vals.append(window_jsd(oh[idx[: len(oh) // 2]].sum(axis=0), oh[idx[len(oh) // 2:]].sum(axis=0)))
        floor[sp] = {"mean": float(np.mean(vals)), "ci95": ci(vals)}

    report = {"window": [WIN_START, WIN_END], "n_boot": N_BOOT, "noise_floor_half_split": floor,
              "between_native_sets": window_jsd(native_oh["ara"].sum(axis=0), native_oh["zea"].sum(axis=0)),
              "runs": {}}

    for (gene_sp, model_sp), genes in runs.items():
        ids = sorted(genes)
        before = one_hot([genes[i]["before"] for i in ids])
        after = one_hot([genes[i]["after"] for i in ids])
        n = len(ids)
        entry = {}
        for target in ("ara", "zea"):
            own = target == gene_sp
            nat = native_oh[target]

            def stats(idx, nat_idx):
                nat_sum = before[idx].sum(axis=0) if own else nat[nat_idx].sum(axis=0)
                jb = window_jsd(before[idx].sum(axis=0), nat_sum)
                ja = window_jsd(after[idx].sum(axis=0), nat_sum)
                return jb, ja

            obs_b, obs_a = stats(np.arange(n), np.arange(len(nat)))
            boot = np.array([stats(RNG.integers(0, n, n), RNG.integers(0, len(nat), len(nat)))
                             for _ in range(N_BOOT)])
            entry[f"to_native_{target}"] = {
                "before": obs_b, "before_ci95": ci(boot[:, 0]),
                "after": obs_a, "after_ci95": ci(boot[:, 1]),
                "delta": obs_a - obs_b, "delta_ci95": ci(boot[:, 1] - boot[:, 0]),
                "circular_own_species": own,
            }
        report["runs"][f"{gene_sp}_genes_{model_sp}_model"] = entry

    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"JSD (bits), positions {WIN_START}-{WIN_END}, mean over 31 bp windows; "
          f"95% bootstrap CI ({N_BOOT} resamples)")
    print(f"native ara vs zea: {report['between_native_sets']:.4f}   noise floor (half-split): "
          f"ara {floor['ara']['mean']:.4f} {floor['ara']['ci95'][0]:.4f}-{floor['ara']['ci95'][1]:.4f}, "
          f"zea {floor['zea']['mean']:.4f} {floor['zea']['ci95'][0]:.4f}-{floor['zea']['ci95'][1]:.4f}\n")
    print(f"{'run':22s} {'target':6s} {'before [CI]':26s} {'after [CI]':26s} {'delta [CI]':26s}")
    for run, entry in report["runs"].items():
        for target, e in entry.items():
            f3 = lambda v, c: f"{v:.4f} [{c[0]:.4f}, {c[1]:.4f}]"
            d = f"{e['delta']:+.4f} [{e['delta_ci95'][0]:+.4f}, {e['delta_ci95'][1]:+.4f}]"
            note = "  (own species, circular)" if e["circular_own_species"] else ""
            print(f"{run:22s} {target[-3:]:6s} {f3(e['before'], e['before_ci95']):26s} "
                  f"{f3(e['after'], e['after_ci95']):26s} {d}{note}")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
