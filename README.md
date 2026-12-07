# Hiding a Moth on Tree Bark with Swarm Intelligence

Can a search algorithm find where, and how, to place a moth on a tree so it's hardest to spot? I compared **Dispersive Flies Optimisation (DFO)** with four other search methods to find out.

![Poorly placed moth vs DFO placement vs DFO placement and colour](results/before_after.png)

## The idea
I put a moth cut-out on a photo of a tree trunk and gave every possible placement a "how easy is it to spot?" score. **Lower = better hidden.**

The score compares the moth with a ring of bark around it:
- brightness differences
- colour differences
- edge (texture) differences
- a big penalty if the ring isn't bark (leaves or sky)

## What the algorithms could change
| Version | What the algorithm controls |
|---|---|
| **4-D** | position (x, y), angle, size |
| **6-D** | + brightness and warmth (colour) |
| **7-D** | + blending with the bark underneath |

## How I compared them
- **5 methods:** DFO, random search, hill-climber, genetic algorithm (GA) and particle swarm optimisation (PSO)
- **Same budget for all:** 3,030 score checks per run, 30 runs each
- **Statistics:** Mann–Whitney U tests with Holm correction, plus Vargha–Delaney A12 effect sizes
- **Parameter study:** tested DFO with different swarm sizes and disturbance values

## Results
Final score, mean ± SD over 30 runs (lower is better):

| Method | 4-D | 6-D | 7-D |
|---|---|---|---|
| DFO | 45.11 ± 1.58 | 6.15 ± 0.86 | 2.58 ± 0.76 |
| Random search | 45.15 ± 0.58 | 9.83 ± 1.84 | 7.24 ± 1.58 |
| Hill-climber | 44.16 ± 0.39 | 6.29 ± 0.24 | 3.08 ± 0.38 |
| GA | 43.75 ± 0.66 | 5.76 ± 0.20 | 2.86 ± 0.49 |
| PSO | **43.55 ± 0.66** | **5.63 ± 0.19** | **2.51 ± 0.89** |

## What I found
- **DFO was competitive, but not the best.** In 4-D it did no better than random search, and PSO and GA came out on top.
- **Changing colour mattered more than the algorithm.** Letting the moth change colour cut DFO's score from 45.1 to 6.2.
- **The rules of the test matter as much as the algorithm.** In 7-D, which method wins depends on the blending limit I chose.
- **I found and fixed a bug in my own setup.** At first the moth could sit at the edge of the photo, where the ring of bark gets cut off and the score looks better than it should. After the fix, the winners on the border dropped from 28/30 to 4/30.

## Honest limitations
The score is a hand-made formula, not a real predator. It's one moth on one tree, and only DFO was tuned, so the comparison is fair on budget but not on tuning effort.

## Files
| File / folder | What it is |
|---|---|
| `camo_core.py` | Loads the images, places the moth and calculates the score |
| `algorithms.py` | DFO, random search, hill-climber, GA and PSO |
| `run_experiments.py` | Runs all the experiments |
| `analyse_stats.py` | Statistical tests |
| `results/` | Results and figures |
| `moth.jpg`, `Tree_with_bark.jpg` | Input images |
| `HOW_TO_RUN.md` | Instructions for running the code |

## How to run
See [HOW_TO_RUN.md](HOW_TO_RUN.md) for instructions.

## Credits
- **DFO:** M. M. al-Rifaie (2014), *Dispersive Flies Optimisation*, FedCSIS.
- **Photos:** PHOTO_SOURCE

Made for the COMP1805 Natural Computing module at the University of Greenwich.
