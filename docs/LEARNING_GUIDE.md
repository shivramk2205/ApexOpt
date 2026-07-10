# ApexOpt Learning Guide

A hands-on path from zero to running your own adaptive optimization experiments.

## Prerequisites

- Python 3.12+
- Basic NumPy familiarity
- Curiosity about metaheuristics (no PhD required)

## Step 1 — Install

```bash
git clone https://github.com/shivramk2205/ApexOpt.git
cd ApexOpt
pip install -e ".[dev]"
```

## Step 2 — Your First Run (30 seconds)

```bash
apexopt --benchmarks sphere --runs 1 --iterations 100
```

Open `output/plots/sphere_dashboard.png` — you'll see convergence, diversity, strategy timeline, and usage distribution in one view.

## Step 3 — Understand What Happened

Read the iteration log:

```bash
head output/logs/sphere_run000.csv
```

Columns: `iteration`, `best_fitness`, `mean_fitness`, `diversity`, `strategy`, `variance`.

Watch how `strategy` changes as `diversity` and `stagnation` evolve. This is ApexOpt's adaptive behavior in action.

## Step 4 — Run the Python API

```python
from apexopt import OptimizationEngine, load_config
from apexopt.benchmarks.functions import Rastrigin

config = load_config(overrides={
    "population": {"size": 30, "dimensions": 10},
    "optimization": {"max_iterations": 200},
})

bench = Rastrigin()
bounds = bench.get_bounds(10)

engine = OptimizationEngine(config, seed=42)
results = engine.optimize(fitness_fn=bench, bounds=bounds)

print(f"Best fitness: {results['best_fitness']:.6e}")
print(f"Strategies used: {results['strategy_usage']}")
```

## Step 5 — Experiment with Thresholds

Edit `configs/default.yaml` or pass overrides:

```python
config = load_config(overrides={
    "strategy": {
        "diversity_low_threshold": 0.2,   # switch to ACO earlier
        "stagnation_limit": 5,             # switch to GWO sooner
        "final_refinement_ratio": 0.7,     # SA starts at 70%
    }
})
```

Run the same benchmark twice with different thresholds and compare `output/plots/*_strategy_timeline.png`.

## Step 6 — Add Your Own Optimizer

```python
from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import register_optimizer
import numpy as np

@register_optimizer
class RandomWalk(BaseOptimizer):
    name = "random_walk"

    def step(self, positions, fitness, iteration, max_iterations):
        step_size = 0.1 * (1 - iteration / max_iterations)
        return positions + np.random.uniform(-step_size, step_size, positions.shape)
```

Import your module before running. The selector won't use it automatically — you'd extend `adaptive_selector.py` to include it in the rule set.

## Step 7 — Benchmark Suite

| Function | Why study it |
|----------|-------------|
| **Sphere** | Baseline — should converge fast |
| **Rastrigin** | Many local minima — tests ACO re-diversification |
| **Ackley** | Deceptive flat outer region — tests GWO escape |
| **Rosenbrock** | Narrow valley — tests SA refinement |
| **Schwefel** | Global optimum far from local ones — hardest test |

```bash
apexopt --benchmarks sphere rastrigin ackley --runs 10 --iterations 300
```

Compare `output/comparison_boxplot.png` and `output/statistical_comparison.txt` (Wilcoxon tests).

## Step 8 — Read the Algorithm

Deep dive: [ALGORITHM.md](ALGORITHM.md)

Source code walkthrough order:
1. `adaptive_selector.py` — the decision rules
2. `engine.py` — the main loop
3. `visualization/engine.py` — how plots are generated

## Step 9 — Run Tests

```bash
pytest tests/ -v
```

Tests cover core components, each optimizer, and end-to-end integration.

## Common Questions

**Q: Why does strategy switch so often?**  
Increase `min_iterations_before_switch` in config.

**Q: Can I use this on my own function?**  
Yes. Pass any `fitness_fn: np.ndarray → float` and matching bounds to `engine.optimize()`.

**Q: How do I cite this?**  
See the BibTeX entry in [ALGORITHM.md](ALGORITHM.md).

## Next Steps

- Fork the repo and add PSO or CMA-ES as a new optimizer plugin
- Tune thresholds for your specific problem domain
- Open a PR with improvements — see [CONTRIBUTING.md](../CONTRIBUTING.md)
