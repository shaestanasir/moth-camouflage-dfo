# Camouflage with Dispersive Flies Optimisation (mini-project)

Problem: Where should a moth sit on a tree trunk and what appearance should it have, making it most difficult to see? A search method (an optimiser) explores various moth settings and a fitness function rates each moth according to how difficult it is to spot (lower the better hidden). The most investigated method is the Dispersive Flies Optimisation (DFO). It is compared with four other methods (Random search, Hill climber, Genetic algorithm, Particle swarm).

## Setup
To install the packages use pip: pip install numpy scipy matplotlib pillow

Make sure Tree_with_bark.jpg and moth.jpg are saved with the code.

## Run
Do a --quick test first (this is going to overwrite the results)

1. python run_experiments.py all --quick
This is going to take 2-3 minutes, only checks if the code works.

2. python run_experiments.py compare
5 algorithms * 30 runs, 4-D and 6-D genome

3. python run_experiments.py tune
DFO population size * disturbance threshold grid

4. python run_experiments.py advanced
Colour-changing moth, second-opinion bark check, pictures

5. python run_experiments.py visuals
Fitness landscape, swarm snapshots, animated GIF

6. python run_experiments.py delta
Larger disturbance values for DFO vs PSO 

7. python run_experiments.py pattern
7-D genome (colour + capped fade towards the bark)

8. python analyse_stats.py
Two-sided statistics from the results saved

- The seeds are fixed for all random runs (1000+ run number), which means it is possible to repeat the results.

## Files 

| File | What it is |
|----|----|
|`camo_core.py` | The colours for the moth cut-out and the genome are stored in this file. This file contains the problem: moth cut out genome, fitness function (WEIGHTS), colour change, fade gene(BLEND_MAX), second opinion bark check.|
|`algorithms.py`| DFO + 4 comparison methods, all with the same number of fitness evaluations (in addition to DFO) |
|`run_experiments.py` | runs the experiments & creates the tables, graph, pictures and GIF |
|`analyse_stats.py` | Two sided Mann-Whitney tests with Holm correction A12 and confidence intervals |


## Genome versions

| Version | Numbers | Meaning |
|----|----|----|
| 4-D | x,y, angle, scale | only places the moth |
| 6-D | + brightness, warmth | the moth may also change the colour |
| 7-D | +blend | the moth may also fade towards the bark under it, by at most `BLEND_MAX` (0.6 from the main results. 0.3 in the sensitivity test) |


## Results
| Output | What it shows |
|----|----|
|`compare_stats_4d/6d/7d.csv`, `compare_runs_*.csv`, `convergence_*.png`, `boxplot_*.png` | 5 algorithms * 30 runs for each genome version |
| `stats_two_sided.csv` (from `analyse_stats.py`) | two-sided tests, Holm corrected, A12 |
| `tune_grid.csv`, `tune_heatmap.png` | DFO population size  * disturbance threshold |
| `delta_extend.csv`, `delta_extend.png` | larger disturbance thresholds |
| `advanced_colour.csv`, `best_genomes.csv`, `before_after.png` | 4-D against 6-D winning settings, pictures |
| `anomaly_check.csv`, `anomaly_boxplot.png` | second opinion check against real bark patches |
| `best_genomes_7d.csv`, `pattern_check.csv`, `pattern_before_after.png` | the 7-D (fade) experiment |
| `fitness_landscape.png`, `swarm_snapshots.png`, `dfo_swarm.gif` | visualisations |
| `sensitivity_blend03/` | the 7-D experiment repeated with `BLEND_MAX = 0.3` |
| `before_border_fix/` | an earlier run; prior to moth being separated from the picture border |

## Known limits
- The fitness is not an actual predator, but a hand made score. It employs human like colour(CIELAB), one moth and one tree.
- When a second opinion bark check is performed it will look for the same colours as the fitness, but will not see where the moth is.
- There are several winning settings on the edge of their allowable range (smallest size, darkest colour, maximum fade, which affects the results).
- DFO is a swarm method, not an evolutionary one; and that the reports "evolution" is just a metaphor.

## Declarations 
- I used Claude to improve my grammar, spelling, structuring of the sentences, to plan the experiments and to find mistakes. All the ideas, content and analysis are my own.
- Image sources: [moth.jpg, Tree_with_bark.jpg:  Pinterest]