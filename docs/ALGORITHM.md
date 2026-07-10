# The ApexOpt Algorithm

> **Author:** [Shiv Ram](https://github.com/shivramk2205)  
> **License:** MIT — see [LICENSE](../LICENSE)

## Problem

Single metaheuristics excel in some landscape types and fail in others:

| Algorithm | Strength | Weakness |
|-----------|----------|----------|
| **DE** | Global exploration when population is spread | Stalls when diversity collapses |
| **ACO** | Re-diversification from archived solutions | Slow on unimodal valleys |
| **GWO** | Directed escape from stagnation | Can over-exploit too early |
| **SA** | Fine local refinement | Poor global search alone |

**ApexOpt's insight:** No single algorithm should run for the entire budget. The right optimizer depends on *what the population is doing right now*.

## Core Loop

At every iteration `k`:

```
1. Compute diagnostics
   ├── diversity_index      (pairwise distance, normalized)
   ├── fitness_variance     (spread of fitness values)
   ├── improvement_rate     (sliding-window fitness gain)
   └── stagnation_count     (iterations without improvement)

2. AdaptiveStrategySelector.select(metrics)
   └── Returns: de | aco | gwo | sa

3. Selected optimizer.step(positions, fitness, k, max_iter)
   └── Generates candidate positions

4. PopulationManager.evaluate + select
5. EliteMemory.update(best solutions)
6. Record history for visualization
```

## Selection Rules (Priority Order)

```
IF progress ≥ final_refinement_ratio (default 80%)
    → SA   (endgame local refinement)

ELIF diversity < low_threshold (default 0.3)
    → ACO  (re-diversify from archive)

ELIF stagnation ≥ stagnation_limit (default 10)
    → GWO  (hierarchical escape)

ELIF diversity ≥ high_threshold AND improvement < threshold
    → DE   (exploit spread via difference vectors)

ELSE
    → Continue current optimizer (min tenure prevents thrashing)
```

### Why Rules, Not Reinforcement Learning?

A Multi-Armed Bandit or RL selector needs thousands of training episodes. For a single 500-iteration run, domain-expert rules derived from decades of metaheuristic research are more reliable and interpretable.

## Key Design Decisions

### Minimum Tenure (Hysteresis)

Each optimizer must run for at least `min_iterations_before_switch` (default 5) iterations before another switch is allowed. This prevents **thrashing** — rapid oscillation between algorithms that wastes the evaluation budget.

### Elite Memory

A bounded archive of the best solutions ever found. When diversity is critically low, a fraction of the worst population members are replaced with elite solutions, giving ACO and other optimizers proven starting points.

### Plugin Architecture

Optimizers implement `BaseOptimizer.step()`. The engine never imports optimizer internals — new algorithms are added via `@register_optimizer` with zero changes to core code.

## Diagnostics in Detail

### Diversity Index

Normalized mean pairwise Euclidean distance between population members:

```
diversity = mean(||x_i - x_j||) / diagonal(bounds)
```

Ranges from 0 (collapsed) to ~1 (fully spread).

### Improvement Rate

Fitness improvement over a sliding window of recent iterations, normalized by the current best fitness. Low improvement with high diversity signals that DE's difference vectors are the right tool.

### Stagnation Count

Consecutive iterations where best fitness did not improve. High stagnation triggers GWO's directed hierarchical search.

## Reading the Code

| File | What to study |
|------|---------------|
| `apexopt/strategy/adaptive_selector.py` | The brain — selection rules |
| `apexopt/engine.py` | Main optimization loop |
| `apexopt/core/diversity.py` | How diversity is measured |
| `apexopt/core/convergence.py` | Improvement & stagnation tracking |
| `apexopt/optimizers/de.py` | Classic DE/rand/1/bin |
| `apexopt/optimizers/aco.py` | Continuous ACO-R with Gaussian kernels |
| `apexopt/optimizers/gwo.py` | Grey Wolf encircling mechanism |
| `apexopt/optimizers/sa.py` | Population-based simulated annealing |

## Citation

```bibtex
@software{apexopt2026,
  author  = {Shiv Ram},
  title   = {ApexOpt: Adaptive Hybrid Evolutionary Optimization Framework},
  year    = {2026},
  url     = {https://github.com/shivramk2205/ApexOpt},
  license = {MIT}
}
```
