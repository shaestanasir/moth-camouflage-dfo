"""
algorithms.py - the five search methods (optimisers) that are compared.

What an optimiser does here:
Each moth is a short list of numbers between 0 and 1, called a "genome" (where it sits, its size,
its angle and, in the bigger versions, its colour). The fitness function (in camo_core.py) gives
each genome a score = how easy the moth is to see. Lower is better. Every optimiser below tries
to find the genome with the lowest score.

Fair comparison:
All five methods get the same number of fitness evaluations: n * (iters + 1)
(n candidates in each round, iters rounds, plus the first round).

Each method returns three things:
the best genome found, its fitness score, and the history
(history[i] = best score found after (i + 1) * n evaluations; used for the convergence graph).

DFO       : Dispersive Flies Optimisation (the method studied)
Random    : random search (baseline: to check that the clever methods really do something)
HillClimb : hill climber with restarts (simple local search)
GA        : genetic algorithm (an evolutionary method)
PSO       : particle swarm optimisation (another swarm method)
"""

import numpy as np


def _clip(x):
    # Keeping every number inside 0..1 (allowed range for a genome).
    return np.clip(x, 0.0, 1.0)


# ------------------------------------------------------------------ DFO
def dfo(f, dim, n, iters, rng, delta=0.01, track=False):
    """Dispersive Flies Optimisation: n flies sit on a ring, so fly i has two neighbours (i-1 and i+1).
    delta = disturbance threshold = chance that one number of a fly jumps to a random value.
    track=True also returns the positions of all flies in every round (used for the GIF)."""

    flies = rng.random((n, dim))
    fit = np.array([f(x) for x in flies])
    hist, traj = [fit.min()], [flies.copy()]            # hist = best score over time, traj = positions over time
    for _ in range(iters):
        best = int(fit.argmin())                        # the best fly of the swarm; it stays where it is (elitism)
        new = flies.copy()
        for i in range(n):
            if i == best:
                continue
            l, r = (i - 1) % n, (i + 1) % n             # the two neighbours on the ring
            nb = flies[l] if fit[l] < fit[r] else flies[r]      # the better of the two neighbours
            for d in range(dim):
                if rng.random() < delta:                # disturbance: this number jumps somewhere random (stops the swarm getting stuck)
                    new[i, d] = rng.random()
                else:                                   # new position = neighbour + random fraction of (best fly - this fly)
                    new[i, d] = nb[d] + rng.random() * (flies[best, d] - flies[i, d])
        flies = _clip(new)
        fit = np.array([f(x) for x in flies])
        hist.append(min(hist[-1], fit.min()))
        traj.append(flies.copy())
    b = int(fit.argmin())
    out = (flies[b], fit[b], np.array(hist))
    return out + (traj,) if track else out


# --------------------------------------------------------------- baselines
def random_search(f, dim, n, iters, rng):
    """Baseline: just trying completely random genomes and keeping the best one."""
    best_f, best_g, hist = np.inf, None, []
    for e in range(n * (iters + 1)):
        g = rng.random(dim)
        v = f(g)
        if v < best_f:
            best_f, best_g = v, g
        if (e + 1) % n == 0:                            # save the best score after every n evaluations
            hist.append(best_f)
    return best_g, best_f, np.array(hist)


def hillclimb(f, dim, n, iters, rng, sigma=0.08, patience=60):
    """Simple local search: take a small random step and keep it only if the score gets lower (better).
    If there was no improvement for `patience` steps in a row, start again from a new random point.
    sigma = typical step size."""
    total = n * (iters + 1)
    cur = rng.random(dim); cur_f = f(cur); evals = 1
    best_g, best_f, stall, hist = cur.copy(), cur_f, 0, []
    while True:
        while len(hist) < evals // n:                   # save the best score after every n evaluations
            hist.append(best_f)
        if evals >= total:
            break
        cand = _clip(cur + rng.normal(0, sigma, dim))
        v = f(cand); evals += 1
        if v < cur_f:
            cur, cur_f, stall = cand, v, 0
        else:
            stall += 1
        if cur_f < best_f:
            best_g, best_f = cur.copy(), cur_f
        if stall >= patience and evals < total:         # stuck: restart from a new random point
            cur = rng.random(dim); cur_f = f(cur); evals += 1; stall = 0
            if cur_f < best_f:
                best_g, best_f = cur.copy(), cur_f
    return best_g, best_f, np.array(hist)


def ga(f, dim, n, iters, rng, p_cross=0.9, p_mut=0.2, sigma=0.1, tour=3):
    """Genetic algorithm.
    p_cross = chance that two parents are mixed    p_mut = chance that a number is mutated
    sigma   = size of a mutation                   tour  = number of genomes in each tournament"""
    pop = rng.random((n, dim)); fit = np.array([f(x) for x in pop])
    hist = [fit.min()]
    for _ in range(iters):
        elite = pop[fit.argmin()].copy()                # the best genome is copied unchanged into the next round
        kids = []
        while len(kids) < n - 1:

            pick = lambda: pop[min(rng.integers(0, n, tour), key=lambda j: fit[j])]   # tournament: best of `tour` random genomes
            a, b = pick(), pick()
            if rng.random() < p_cross:
                al = rng.random(dim)
                c = al * a + (1 - al) * b               # crossover: mix the two parents
            else:
                c = a.copy()
            mut = rng.random(dim) < p_mut
            c = c + mut * rng.normal(0, sigma, dim)     # mutation: small random change to some numbers
            kids.append(_clip(c))
        pop = np.vstack([elite] + kids)
        fit = np.array([f(x) for x in pop])
        hist.append(min(hist[-1], fit.min()))
    b = int(fit.argmin())
    return pop[b], fit[b], np.array(hist)


def pso(f, dim, n, iters, rng, w=0.7, c1=1.5, c2=1.5, vmax=0.2):
    """Particle swarm optimisation: n particles fly through the search space. Each particle remembers
    its own best place and knows the best place found by the whole swarm. Both pull its speed towards them.

    w  = how much of the old speed is kept (inertia)
    c1 = pull towards the particle's own best place
    c2 = pull towards the best place of the whole swarm
    vmax = speed limit"""
    x = rng.random((n, dim)); v = rng.uniform(-0.1, 0.1, (n, dim))   # positions and speeds
    fx = np.array([f(p) for p in x])
    pbest, pf = x.copy(), fx.copy()                     # each particle's own best place and its score
    g = pbest[pf.argmin()].copy(); gf = pf.min()        # best place of the whole swarm and its score
    hist = [gf]
    for _ in range(iters):
        r1, r2 = rng.random((n, dim)), rng.random((n, dim))
        v = np.clip(w * v + c1 * r1 * (pbest - x) + c2 * r2 * (g - x), -vmax, vmax)  # new speed = old speed + two pulls (capped at vmax)
        x = _clip(x + v)
        fx = np.array([f(p) for p in x])
        better = fx < pf
        pbest[better], pf[better] = x[better], fx[better]
        if pf.min() < gf:
            g, gf = pbest[pf.argmin()].copy(), pf.min()
        hist.append(gf)
    return g, gf, np.array(hist)


# Lets run_experiments.py find each method by its name.
ALGORITHMS = {"DFO": dfo, "Random": random_search, "HillClimb": hillclimb, "GA": ga, "PSO": pso}