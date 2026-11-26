"""GC content before/after optimisation (max-fitness sequence) with 95% gene-level bootstrap CIs.

Run with:
  python src/analysis/MSR_SSR_regular_shifted_analysis/scripts/ssr_gc_table.py
"""
import numpy as np
from ssr_composition_shift_stats import RUN, SEQUENCE_LENGTH, load_sequences, gc

REGIONS = {"whole (0-3020)": (0, SEQUENCE_LENGTH), "1000-1500": (1000, 1500)}
N_BOOT = 5000
rng = np.random.default_rng(3)

runs = {k: load_sequences(r, "max") for k, r in RUN.items()}
for region, (s, e) in REGIONS.items():
    print(f"\n{region}")
    print(f"{'genes x model':22s} {'before % [CI]':24s} {'after % [CI]':24s} {'delta pp [CI]':24s}")
    for (g, m), genes in runs.items():
        b = np.array([gc(x["before"], s, e) for x in genes.values()]) * 100
        a = np.array([gc(x["after"], s, e) for x in genes.values()]) * 100
        idx = rng.integers(0, len(b), (N_BOOT, len(b)))
        bb, ba, bd = b[idx].mean(1), a[idx].mean(1), (a - b)[idx].mean(1)
        ci = lambda v: f"[{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]"
        print(f"{g}_genes x {m}_model".ljust(22),
              f"{b.mean():5.2f} {ci(bb):17s}", f"{a.mean():5.2f} {ci(ba):17s}",
              f"{(a - b).mean():+5.2f} {ci(bd)}")
