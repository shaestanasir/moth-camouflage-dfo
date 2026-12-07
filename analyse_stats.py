"""
analyse_stats.py - extra statistics for the report, worked out from the saved results.

run_experiments.py prints ONE-SIDED p-values ("is DFO lower than X?"). To say that another method
is better than DFO you need a TWO-SIDED test. This script reads the saved per-run results
(compare_runs_4d.csv, compare_runs_6d.csv, compare_runs_7d.csv) and, for each genome size (4-D, 6-D, 7-D):
    - prints the mean, the median and a 95% bootstrap confidence interval of the mean for every method
    - compares DFO with each other method using a two-sided Mann-Whitney U test
    - corrects the p-values with the Holm correction (4 tests at once) and prints the A12 effect size
    - saves everything to stats_two_sided.csv, inside the results folder that was read

Run it AFTER run_experiments.py, from the folder that contains the results folder:  python analyse_stats.py
For another results folder, give its path:    python analyse_stats.py results/sensitivity_blend03
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "results"       # which results folder to read
ORDER = ["DFO", "Random", "HillClimb", "GA", "PSO"]
rng = np.random.default_rng(0)                                  # fixed seed so the confidence intervals can be repeated


def a12(x, y):
    # Chance that a random run of x is better (lower) than a random run of y (0.5 = no difference, above 0.5 = x is better).
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] < y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y))


def holm(ps):
    # Holm correction for several tests done at once (makes the p-values stricter).
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m, adj, running = len(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def bootstrap_ci(x, n=5000):
    # 95% confidence interval of the mean: resample the runs with replacement many times.
    x = np.asarray(x)
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def read_runs(path):
    # Read compare_runs_*.csv into {algorithm: array of final fitness values}.
    data = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            data.setdefault(row["algorithm"], []).append(float(row["best_fitness"]))
    return {a: np.array(v) for a, v in data.items()}


out_rows = []
for dim in (4, 6, 7):
    path = os.path.join(FOLDER, f"compare_runs_{dim}d.csv")
    if not os.path.exists(path):
        print(f"(skipping {dim}-D: {path} not found)")
        continue
    data = read_runs(path)
    print(f"\n===== {dim}-D problem ({FOLDER}) =====")
    print(f"{'algorithm':10s} {'mean':>7s} {'95% CI of mean':>17s} {'median':>7s}")
    for a in ORDER:
        lo, hi = bootstrap_ci(data[a])
        print(f"{a:10s} {data[a].mean():7.2f} {f'[{lo:.2f}, {hi:.2f}]':>17s} {np.median(data[a]):7.2f}")

    others = [a for a in ORDER if a != "DFO"]
    # two-sided: we want to know if DFO is better OR worse than each other method
    raw = [stats.mannwhitneyu(data["DFO"], data[a], alternative="two-sided").pvalue for a in others]
    adj = holm(raw)
    print("\nDFO compared with each other method (two-sided Mann-Whitney, Holm-corrected):")
    print(f"{'vs':10s} {'p raw':>9s} {'p Holm':>9s} {'A12(DFO better)':>16s}  who is better (by mean)")
    for a, p, q in zip(others, raw, adj):
        better = "DFO" if data["DFO"].mean() < data[a].mean() else a
        if q >= 0.05:                                  # not clearly different after the Holm correction
            better += "  (no clear difference)"
        shown = lambda v: "<0.0001" if v < 0.0001 else f"{v:.4f}"       # print very small p-values as <0.0001
        print(f"{a:10s} {shown(p):>9s} {shown(q):>9s} {a12(data['DFO'], data[a]):16.2f}  {better}")
        out_rows.append([dim, a, f"{p:.6f}", f"{q:.6f}", f"{a12(data['DFO'], data[a]):.3f}", better])

with open(os.path.join(FOLDER, "stats_two_sided.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["dimension", "DFO_vs", "p_raw_two_sided", "p_Holm", "A12_DFO_better", "better_by_mean"])
    w.writerows(out_rows)
print(f"\nSaved {os.path.join(FOLDER, 'stats_two_sided.csv')}")