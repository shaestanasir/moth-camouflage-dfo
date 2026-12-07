"""
run_experiments.py - runs all experiments, creates all graphs, tables and pictures.

    python run_experiments.py compare    # 5 algorithms x 30 runs, in 4-D AND 6-D, + statistics
    python run_experiments.py tune       # To tune the grid of population size N x disturbance threshold (delta)
    python run_experiments.py  advanced   # 6-D colour-changing moth + second-opinion bark check + final pictures
    python run_experiments.py visuals    # fitness landscape, swarm snapshots, animated GIF.
    python run_experiments.py delta      # extra study: larger delta values for DFO, compared with PSO.
    python run_experiments.py pattern    # 7-D genome: colour + capped fade towards the bark ("pattern" gene)
    python run_experiments.py all        # everything above
Use --quick to run a short test (few runs, short budget) and test that it works.
All results are saved in the results/ folder (one GIF and CSV tables).
"""
import argparse, csv, os, time
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")                    # draws graphs straight into files (no window needed)
import matplotlib.pyplot as plt
from PIL import ImageDraw
from scipy import stats

from camo_core import SCENE, Scene, BarkModel, BLEND_MAX
from algorithms import ALGORITHMS, dfo

# Settings used by all experiments
N, ITERS, DELTA = 30, 100, 0.01          # default DFO setting: 30 flies, 100 rounds, disturbance threshold 0.01
RUNS, TUNE_RUNS, BASE_SEED = 30, 10, 1000   # 30 repeats per experiment (10 per cell in the tuning grid); run r uses seed 1000 + r
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")      # the results/ folder next to this file
COLOURS = {"DFO": "tab:green", "Random": "gray", "HillClimb": "tab:orange", "GA": "tab:blue", "PSO": "tab:red"}


# parallel
def _job(args):
    # One run of one algorithm. The seed makes the run repeatable.
    name, dim, n, iters, seed, kw = args
    rng = np.random.default_rng(seed)
    g, f, h = ALGORITHMS[name](SCENE.fitness, dim, n, iters, rng, **kw)[:3]
    return name, seed, float(f), np.asarray(g), np.asarray(h)


def run_jobs(jobs):
    # Run many jobs at the same time, one per CPU core, and return all the results in order.
    t = time.time()
    with Pool() as p:
        res = p.map(_job, jobs, chunksize=1)
    print(f"   ({len(jobs)} runs in {time.time() - t:.0f}s)")
    return res


def save_csv(path, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, path), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def a12(x, y):
    """Vargha-Delaney A12 effect size: the probability that a random run of x is better (lower)
    than a random run of y. 0.5 = no difference, 1.0 = x always better, 0.0 = y always better."""
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] < y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y))


def holm(ps):
    """Holm-Bonferroni correction. If several tests are done at once, some will look
    'significant' just by luck. This makes the p-values stricter to compensate."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m, adj, running = len(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i])   # multiply by the number of tests still left
        adj[i] = min(1.0, running)
    return adj


# compare
def compare(runs, iters, dim=4):
    """Compare the performance of all five algorithms for the dim-D problem, when they each run `runs` times.
    Note: p-values printed are ONE-SIDED (is DFO lower than X?).
    Run analyse_stats.py for the two-sided versions: you need those to say "X is better than DFO"."""
    print(f"\n== 1. Algorithm comparison ({dim}-D genome) ==")
    jobs = [(a, dim, N, iters, BASE_SEED + r, {}) for a in ALGORITHMS for r in range(runs)]
    res = run_jobs(jobs)
    data = {a: [] for a in ALGORITHMS}
    for name, seed, f, g, h in res:
        data[name].append((f, g, h))                 # keep (final fitness, best genome, history) for each run

    finals = {a: np.array([d[0] for d in v]) for a, v in data.items()}
    others = [a for a in ALGORITHMS if a != "DFO"]
    # Compare DFO with every other algorithm: Mann-Whitney U test, one-sided (H1 = DFO is lower), with Holm correction.
    raw = {a: stats.mannwhitneyu(finals["DFO"], finals[a], alternative="less").pvalue for a in others}
    adj = dict(zip(others, holm([raw[a] for a in others])))

    rows = []
    print(f"{'algorithm':10s} {'mean':>7s} {'std':>6s} {'median':>7s} {'best':>7s} {'worst':>7s} "
          f"{'p raw':>8s} {'p Holm':>8s} {'A12(DFO)':>9s}")
    for a, v in finals.items():
        if a == "DFO":
            p_raw, p_adj, eff = "-", "-", "-"
        else:
            p_raw, p_adj, eff = f"{raw[a]:.4f}", f"{adj[a]:.4f}", f"{a12(finals['DFO'], v):.2f}"
        print(f"{a:10s} {v.mean():7.2f} {v.std():6.2f} {np.median(v):7.2f} {v.min():7.2f} {v.max():7.2f} "
              f"{p_raw:>8s} {p_adj:>8s} {eff:>9s}")
        rows.append([a, f"{v.mean():.3f}", f"{v.std():.3f}", f"{np.median(v):.3f}", f"{v.min():.3f}",
                     f"{v.max():.3f}", p_raw, p_adj, eff])
    save_csv(f"compare_stats_{dim}d.csv",
             ["algorithm", "mean", "std", "median", "best", "worst",
              "p_raw_vs_DFO(one-sided MWU)", "p_Holm_adjusted", "A12_DFO_better"], rows)
    save_csv(f"compare_runs_{dim}d.csv", ["algorithm", "run", "best_fitness"],
             [[a, i, f"{f:.4f}"] for a, v in finals.items() for i, f in enumerate(v)])      # every single run (used by analyse_stats.py)

    plt.figure(figsize=(7, 4.2))
    for a, v in data.items():
        h = np.array([d[2] for d in v]); mu, sd = h.mean(0), h.std(0)
        plt.plot(np.arange(len(mu)) * N, mu, label=a, color=COLOURS[a])
        plt.fill_between(np.arange(len(mu)) * N, mu - sd, mu + sd, alpha=0.12, color=COLOURS[a])
    plt.xlabel("Fitness evaluations"); plt.ylabel("Best conspicuousness (lower = better)")
    plt.title(f"Convergence ({dim}-D), mean ± std over {runs} runs"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUT}/convergence_{dim}d.png", dpi=160); plt.close()

    plt.figure(figsize=(6.5, 4))
    bp = plt.boxplot([finals[a] for a in ALGORITHMS], patch_artist=True)
    plt.xticks(range(1, len(ALGORITHMS) + 1), list(ALGORITHMS))
    for patch, a in zip(bp["boxes"], ALGORITHMS):
        patch.set_facecolor(COLOURS[a]); patch.set_alpha(0.5)
    plt.ylabel("Final conspicuousness (lower = better)"); plt.title(f"Final result per algorithm ({dim}-D)")
    plt.tight_layout(); plt.savefig(f"{OUT}/boxplot_{dim}d.png", dpi=160); plt.close()
    return data


# tune
def tune(runs, iters):
    """Trying DFO with different population sizes (N) and disturbance thresholds (delta).
    The budget is kept as equal as possible: a smaller N gets more rounds, a bigger N gets fewer."""
    print("\n== 2. DFO parameter study (equal evaluation budget) ==")
    budget = N * (iters + 1)
    ns, deltas = [10, 20, 30, 50], [0.0, 0.001, 0.01, 0.05, 0.1]
    jobs = [("DFO", 4, n, budget // n - 1, BASE_SEED + r, {"delta": d})
            for n in ns for d in deltas for r in range(runs)]
    res = run_jobs(jobs)
    k, grid_mean, grid_std = 0, np.zeros((len(ns), len(deltas))), np.zeros((len(ns), len(deltas)))
    rows = []
    for i, n in enumerate(ns):
        for j, d in enumerate(deltas):
            v = np.array([r[2] for r in res[k:k + runs]]); k += runs      # the `runs` results that belong to this grid cell
            grid_mean[i, j], grid_std[i, j] = v.mean(), v.std()
            rows.append([n, d, f"{v.mean():.3f}", f"{v.std():.3f}"])
    save_csv("tune_grid.csv", ["N", "delta", "mean_best", "std_best"], rows)
    print("mean best fitness (rows N, cols Δ):")
    print("        " + "  ".join(f"Δ={d:<6}" for d in deltas))
    for i, n in enumerate(ns):
        print(f"N={n:<4d}  " + "  ".join(f"{grid_mean[i, j]:8.2f}" for j in range(len(deltas))))

    fig, ax = plt.subplots(figsize=(6.2, 4))
    im = ax.imshow(grid_mean, cmap="viridis_r")
    ax.set_xticks(range(len(deltas)), [str(d) for d in deltas]); ax.set_yticks(range(len(ns)), [str(n) for n in ns])
    ax.set_xlabel("Disturbance threshold Δ"); ax.set_ylabel("Population size N")
    for i in range(len(ns)):
        for j in range(len(deltas)):
            ax.text(j, i, f"{grid_mean[i, j]:.1f}", ha="center", va="center", color="w", fontsize=9)
    plt.colorbar(im, label="mean best fitness (lower = better)")
    ax.set_title(f"DFO tuning, ~{budget} evaluations, {runs} runs/cell"); plt.tight_layout()
    plt.savefig(f"{OUT}/tune_heatmap.png", dpi=160); plt.close()


# advanced
def advanced(runs, iters):
    """Compare placement-only (4-D) with placement + colour (6-D), run the second-opinion bark
    check, and make the before/after pictures."""
    print("\n== 3. Advanced features: colour-adapting moth + bark-anomaly check ==")
    jobs = ([("DFO", 4, N, iters, BASE_SEED + r, {}) for r in range(runs)] +
            [("DFO", 6, N, iters, BASE_SEED + r, {}) for r in range(runs)] +
            [("Random", 4, N, iters, BASE_SEED + r, {}) for r in range(runs)])
    res = run_jobs(jobs)
    g4, g6, gr = res[:runs], res[runs:2 * runs], res[2 * runs:]
    f4, f6 = np.array([r[2] for r in g4]), np.array([r[2] for r in g6])

    # Save every winning genome, to see what DFO actually found (tiny moth? stuck at a limit?).
    rows = []
    for variant, group in (("4D", g4), ("6D", g6)):
        for i, r in enumerate(group):
            genome = [round(float(x), 3) for x in r[3]]
            genome += [""] * (6 - len(genome))
            rows.append([variant, i, round(r[2], 3)] + genome)
    save_csv("best_genomes.csv",
             ["variant", "run", "fitness", "x", "y", "angle", "scale", "brightness", "warmth"], rows)

    # Is 6-D better than 4-D? (This is expected, because the 6-D space contains the 4-D space.)
    p = stats.mannwhitneyu(f6, f4, alternative="less").pvalue
    print(f"DFO placement only (4-D):        mean {f4.mean():.2f} ± {f4.std():.2f}")
    print(f"DFO placement + colour (6-D):    mean {f6.mean():.2f} ± {f6.std():.2f}   (p = {p:.4f} that 6-D is better)")
    save_csv("advanced_colour.csv", ["variant", "mean", "std", "p_6D_better"],
             [["DFO 4-D", f"{f4.mean():.3f}", f"{f4.std():.3f}", ""], ["DFO 6-D", f"{f6.mean():.3f}", f"{f6.std():.3f}", f"{p:.4f}"]])

    # Second-opinion check: does the moth patch look unusual compared with real bark patches?
    k = min(runs, 10)
    bm = BarkModel(SCENE)
    rng = np.random.default_rng(7)
    sc = {"Naive random\nplacement": [bm.score(SCENE, rng.random(4)) for _ in range(40)],
          "Random search\nbest": [bm.score(SCENE, r[3]) for r in gr[:k]],
          "DFO\n(placement)": [bm.score(SCENE, r[3]) for r in g4[:k]],
          "DFO\n(placement + colour)": [bm.score(SCENE, r[3]) for r in g6[:k]]}
    print(f"\nBark-anomaly score (lower = more bark-like; real bark patches: median {np.median(bm.bark_scores):.1f}, "
          f"95th percentile {bm.threshold:.1f}):")
    rows = []
    for name, v in sc.items():
        print(f"  {name.replace(chr(10), ' '):28s} mean {np.mean(v):6.1f} ± {np.std(v):5.1f}   "
              f"{100 * np.mean(np.array(v) < bm.threshold):3.0f}% pass as bark")
        rows.append([name.replace("\n", " "), f"{np.mean(v):.3f}", f"{np.std(v):.3f}", f"{np.mean(np.array(v) < bm.threshold):.2f}"])
    save_csv("anomaly_check.csv", ["method", "mean_anomaly", "std", "fraction_below_bark_95th_pct"], rows)
    plt.figure(figsize=(7, 4))
    plt.boxplot(list(sc.values())); plt.xticks(range(1, len(sc) + 1), list(sc.keys()))
    plt.axhline(bm.threshold, color="k", ls="--", lw=1, label="95th percentile of real bark patches")
    plt.yscale("log"); plt.ylabel("Bark-anomaly score (lower = more bark-like)")
    plt.title("Second-opinion check against bark statistics"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUT}/anomaly_boxplot.png", dpi=160); plt.close()

    full = Scene(1.0)
    best4 = min(g4, key=lambda r: r[2]); best6 = min(g6, key=lambda r: r[2])
    rng = np.random.default_rng(3)
    worst = max((rng.random(4) for _ in range(300)), key=SCENE.fitness)   # the worst of 300 random placements (a deliberately bad example)
    panels = [(worst, "Poorly placed", SCENE.fitness(worst)),
              (best4[3], "DFO: placement", best4[2]),
              (best6[3], "DFO: placement + colour", best6[2])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 6.2))
    for a, (g, t, f) in zip(ax, panels):
        img = full.render(g); a.imshow(img); a.set_title(f"{t}\nfitness {f:.1f}"); a.axis("off")
        img.save(f"{OUT}/{t.split(':')[0].replace(' ', '_').lower()}_{len(g)}d.png")
    plt.tight_layout(); plt.savefig(f"{OUT}/before_after.png", dpi=150, bbox_inches="tight", pad_inches=0.15); plt.close()
    print("saved before_after.png + best_genomes.csv + individual full-resolution pictures")


# visuals
def visuals(iters):
    """Pictures for understanding: the fitness landscape, snapshots of the swarm, and an animation."""
    print("\n== 4. Visualisations: landscape, swarm snapshots, GIF ==")
    # (a) Fitness landscape: score for every (x, y) position, with the angle and size held fixed.
    nx, ny = 36, 48
    land = np.array([[SCENE.fitness([x, y, 0.5, 0.5]) for x in np.linspace(0, 1, nx)]
                     for y in np.linspace(0, 1, ny)])
    fig, ax = plt.subplots(1, 2, figsize=(9, 6))
    ax[0].imshow(SCENE.bg); ax[0].set_title("Background"); ax[0].axis("off")
    im = ax[1].imshow(np.minimum(land, 120), cmap="magma_r", extent=(0, 1, 1, 0), aspect="auto")   # scores above 120 are shown as 120
    ax[1].set_title("Fitness landscape (light = well hidden)"); ax[1].set_xlabel("x"); ax[1].set_ylabel("y")
    plt.colorbar(im, ax=ax[1], fraction=0.05); plt.tight_layout()
    plt.savefig(f"{OUT}/fitness_landscape.png", dpi=150); plt.close()

    # (b) One DFO run with every fly position recorded (track=True), shown as snapshots and as a GIF.
    g, f, h, traj = dfo(SCENE.fitness, 4, N, iters, np.random.default_rng(BASE_SEED), delta=DELTA, track=True)
    snaps = sorted({0, max(1, iters // 20), iters // 5, iters})
    fig, ax = plt.subplots(1, len(snaps), figsize=(3.2 * len(snaps), 5))
    for a, s in zip(ax, snaps):
        a.imshow(SCENE.bg)
        a.scatter(traj[s][:, 0] * SCENE.W, traj[s][:, 1] * SCENE.H, c="yellow", edgecolors="k", s=28)
        a.set_title(f"iteration {s}"); a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/swarm_snapshots.png", dpi=150); plt.close()

    frames = []
    for s, flies in enumerate(traj):
        im = SCENE.bg.copy(); d = ImageDraw.Draw(im)
        for x, y, *_ in flies:
            cx, cy = x * SCENE.W, y * SCENE.H
            d.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(255, 230, 0), outline=(0, 0, 0))
        d.text((8, 8), f"iteration {s}", fill=(255, 255, 255))
        frames.append(im)
    frames[0].save(f"{OUT}/dfo_swarm.gif", save_all=True, append_images=frames[1:], duration=120, loop=0)
    print("saved fitness_landscape.png, swarm_snapshots.png, dfo_swarm.gif")


# delta_extend
def delta_extend(runs, iters):
    """DFO with larger disturbance thresholds, each are compared with PSO (30 runs each)."""
    print("\n== 5. Extended disturbance study (N=30, larger Δ) vs PSO ==")
    deltas = [0.01, 0.1, 0.2, 0.3, 0.5]
    jobs = ([("DFO", 4, N, iters, BASE_SEED + r, {"delta": d}) for d in deltas for r in range(runs)] +
            [("PSO", 4, N, iters, BASE_SEED + r, {}) for r in range(runs)])
    res = run_jobs(jobs)
    finals = {d: np.array([r[2] for r in res[i * runs:(i + 1) * runs]]) for i, d in enumerate(deltas)}
    pso = np.array([r[2] for r in res[len(deltas) * runs:]])
    raw = [stats.mannwhitneyu(finals[d], pso, alternative="two-sided").pvalue for d in deltas]            # two-sided test
    adj = holm(raw)
    rows = []
    print(f"{'delta':>6s} {'mean':>7s} {'std':>6s} {'median':>7s} {'p vs PSO':>9s} {'p Holm':>8s} {'A12(DFO)':>9s}")
    for d, p, q in zip(deltas, raw, adj):
        v = finals[d]
        print(f"{d:6.2f} {v.mean():7.2f} {v.std():6.2f} {np.median(v):7.2f} {p:9.4f} {q:8.4f} {a12(v, pso):9.2f}")
        rows.append([d, f"{v.mean():.3f}", f"{v.std():.3f}", f"{np.median(v):.3f}", f"{p:.5f}", f"{q:.5f}", f"{a12(v, pso):.2f}"])
    print(f"   PSO reference (default settings): mean {pso.mean():.2f}  std {pso.std():.2f}  median {np.median(pso):.2f}")
    save_csv("delta_extend.csv", ["delta", "mean", "std", "median", "p_raw_vs_PSO(two-sided MWU)",
                                  "p_Holm", "A12_DFO_better"], rows)
    plt.figure(figsize=(6.5, 4))
    bp = plt.boxplot([finals[d] for d in deltas] + [pso], patch_artist=True)
    plt.xticks(range(1, len(deltas) + 2), [f"Δ={d}" for d in deltas] + ["PSO"])
    for patch, c in zip(bp["boxes"], ["tab:green"] * len(deltas) + ["tab:red"]):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    plt.ylabel("Final conspicuousness (lower = better)")
    plt.title(f"DFO (N=30) with larger disturbance vs PSO, {runs} runs each")
    plt.tight_layout(); plt.savefig(f"{OUT}/delta_extend.png", dpi=160); plt.close()


# pattern
def pattern(runs, iters):
    """7-D problem: placing + colour + capped fade towards the bark below moth.
    Compares all 5 algorithms in 7-D, compares DFO 6-D with DFO 7-D and performs the bark check."""
    print("\n== 6. Pattern gene: 7-D genome (placement + colour + capped blend towards the bark) ==")
    data = compare(runs, iters, dim=7)
    res6 = run_jobs([("DFO", 6, N, iters, BASE_SEED + r, {}) for r in range(runs)])      # DFO in 6-D again, for a fair comparison
    f6, g6 = np.array([r[2] for r in res6]), [r[3] for r in res6]
    f7, g7 = np.array([d[0] for d in data["DFO"]]), [d[1] for d in data["DFO"]]
    p = stats.mannwhitneyu(f7, f6, alternative="two-sided").pvalue
    print(f"DFO 6-D (colour only):      mean {f6.mean():.2f} ± {f6.std():.2f}   median {np.median(f6):.2f}")
    print(f"DFO 7-D (colour + blend):   mean {f7.mean():.2f} ± {f7.std():.2f}   median {np.median(f7):.2f}   "
          f"(two-sided p = {p:.4f}, A12 = {a12(f7, f6):.2f})")

    # Winning genomes of every algorithm, to see how much fade was used.
    rows = [[a, i, round(d[0], 3)] + [round(float(x), 3) for x in d[1]]
            for a, v in data.items() for i, d in enumerate(v)]
    save_csv("best_genomes_7d.csv",
             ["algorithm", "run", "fitness", "x", "y", "angle", "scale", "brightness", "warmth", "blend"], rows)
    blend = np.array([float(x[6]) for x in g7])
    print(f"DFO 7-D blend gene: median {np.median(blend):.2f}, at its maximum (>=0.99) in "
          f"{int((blend >= 0.99).sum())} of {len(blend)} runs   (actual fade = {BLEND_MAX} x gene)")

    # Second-opinion check on the first few runs.
    k = min(runs, 10)
    bm = BarkModel(SCENE)
    s6 = [bm.score(SCENE, g) for g in g6[:k]]
    s7 = [bm.score(SCENE, g) for g in g7[:k]]
    print(f"Bark-anomaly (real bark 95th pct = {bm.threshold:.1f}):  6-D mean {np.mean(s6):.1f}   7-D mean {np.mean(s7):.1f}   "
          f"pass as bark: 6-D {100 * np.mean(np.array(s6) < bm.threshold):.0f}%  7-D {100 * np.mean(np.array(s7) < bm.threshold):.0f}%")
    save_csv("pattern_check.csv", ["variant", "mean_fitness", "std_fitness", "mean_anomaly", "fraction_below_bark_95th_pct"],
             [["DFO 6-D", f"{f6.mean():.3f}", f"{f6.std():.3f}", f"{np.mean(s6):.3f}", f"{np.mean(np.array(s6) < bm.threshold):.2f}"],
              ["DFO 7-D", f"{f7.mean():.3f}", f"{f7.std():.3f}", f"{np.mean(s7):.3f}", f"{np.mean(np.array(s7) < bm.threshold):.2f}"]])

    full = Scene(1.0)
    b6 = min(range(runs), key=lambda i: f6[i]); b7 = min(range(runs), key=lambda i: f7[i])
    fig, ax = plt.subplots(1, 2, figsize=(9, 6.2))
    for a, (g, t, f) in zip(ax, [(g6[b6], "DFO: placement + colour (6-D)", f6[b6]),
                                 (g7[b7], "DFO: + bark blend (7-D)", f7[b7])]):
        img = full.render(g); a.imshow(img); a.set_title(f"{t}\nfitness {f:.1f}"); a.axis("off")
        img.save(f"{OUT}/pattern_{len(g)}d.png")
    plt.tight_layout(); plt.savefig(f"{OUT}/pattern_before_after.png", dpi=150, bbox_inches="tight", pad_inches=0.15); plt.close()
    print("saved best_genomes_7d.csv, pattern_check.csv, pattern_before_after.png")


# main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all", choices=["compare", "tune", "advanced", "visuals", "delta", "pattern", "all"])
    ap.add_argument("--quick", action="store_true", help="tiny run just to test everything works")
    import sys
    if len(sys.argv) == 1:            # pressed Run with no arguments -> do a safe quick test instead of a long run
        sys.argv += ["all", "--quick"]
        print("No arguments given: doing a QUICK TEST of everything. For the real run use:  all  (no --quick)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    # --quick = 3 runs, 15 rounds (only to check that the code works); otherwise the real settings
    runs, truns, iters = (3, 2, 15) if a.quick else (RUNS, TUNE_RUNS, ITERS)
    if a.what in ("compare", "all"):
        compare(runs, iters, dim=4)
        compare(runs, iters, dim=6)
    if a.what in ("tune", "all"): tune(truns, iters)
    if a.what in ("advanced", "all"): advanced(runs, iters)
    if a.what in ("visuals", "all"): visuals(iters)
    if a.what in ("delta", "all"): delta_extend(runs, iters)
    if a.what in ("pattern", "all"): pattern(runs, iters)
    print("\nDone, check the results/ folder.")