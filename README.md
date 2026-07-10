# ApexOpt

<div align="center">

**Adaptive Hybrid Evolutionary Optimization Framework**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/shivramk2205/ApexOpt/actions/workflows/ci.yml/badge.svg)](https://github.com/shivramk2205/ApexOpt/actions)
[![Stars](https://img.shields.io/github/stars/shivramk2205/ApexOpt?style=social)](https://github.com/shivramk2205/ApexOpt)

*Learn how to build an intelligent optimizer that switches between DE, ACO, GWO, and SA in real time.*

**Created by [Shiv Ram](https://github.com/shivramk2205)**

[Quick Start](#quick-start) · [Learning Guide](docs/LEARNING_GUIDE.md) · [Algorithm Deep Dive](docs/ALGORITHM.md) · [Visualizations](#visualizations)

</div>

---

## What is ApexOpt?

Most optimization frameworks run **one algorithm** for the entire search. ApexOpt is different — it monitors your population every iteration and **dynamically selects** the best metaheuristic for the current search state.

```
                    ┌─────────────────────────────┐
                    │   Population Diagnostics    │
                    │ diversity · variance ·      │
                    │ improvement · stagnation    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  Adaptive Strategy Selector │
                    │     (ApexOpt's Brain)       │
                    └──┬──────┬──────┬──────┬─────┘
                       │      │      │      │
                      DE    ACO    GWO     SA
```

| When population is... | ApexOpt switches to... | Why |
|----------------------|------------------------|-----|
| In final 20% of budget | **Simulated Annealing** | Fine local refinement |
| Low diversity (collapsed) | **Ant Colony Optimization** | Re-diversify from archive |
| Stagnating (stuck) | **Grey Wolf Optimizer** | Hierarchical escape |
| High diversity, slow progress | **Differential Evolution** | Exploit spread |

> **New to metaheuristics?** Start with the [Learning Guide](docs/LEARNING_GUIDE.md) — a step-by-step tutorial from install to your first custom experiment.

---

## Visualizations

ApexOpt ships with a built-in visualization engine that produces publication-quality plots:

### Optimization Dashboard

All key metrics in one view — convergence, diversity, strategy timeline, and usage distribution:

![Rastrigin Dashboard](docs/assets/rastrigin_dashboard.png)

### Strategy Timeline

See exactly when and why each optimizer was active:

![Strategy Timeline](docs/assets/rastrigin_strategy_timeline.png)

### Fitness Landscape

2D heatmap with the found optimum marked (works on any benchmark):

![Fitness Landscape](docs/assets/rastrigin_landscape.png)

### Multi-Benchmark Comparison

Median convergence with IQR bands across runs:

![Combined Convergence](docs/assets/combined_convergence.png)

---

## Quick Start

### Install

```bash
git clone https://github.com/shivramk2205/ApexOpt.git
cd ApexOpt
pip install -e ".[dev]"
```

### CLI — One Command

```bash
# Quick demo (Sphere, 1 run, 100 iterations)
apexopt --benchmarks sphere --runs 1 --iterations 100

# Full benchmark suite
apexopt --benchmarks sphere rastrigin ackley --runs 10 --iterations 300
```

Plots are saved to `output/plots/`. Logs go to `output/logs/`.

### Python API

```python
from apexopt import OptimizationEngine, load_config
from apexopt.benchmarks.functions import Rastrigin

config = load_config(overrides={
    "population": {"size": 50, "dimensions": 30},
    "optimization": {"max_iterations": 500},
})

bench = Rastrigin()
engine = OptimizationEngine(config, seed=42)
results = engine.optimize(fitness_fn=bench, bounds=bench.get_bounds(30))

print(f"Best fitness: {results['best_fitness']:.6e}")
print(f"Strategy usage: {results['strategy_usage']}")
```

See [examples/quick_start.py](examples/quick_start.py) for a complete runnable example.

---

## Learn the Algorithm

| Resource | Description |
|----------|-------------|
| [Learning Guide](docs/LEARNING_GUIDE.md) | Hands-on tutorial — install to experiments |
| [Algorithm Deep Dive](docs/ALGORITHM.md) | Selection rules, diagnostics, code walkthrough |
| [NOTICE](NOTICE) | Attribution and intellectual property |

### Recommended Reading Order

1. Run `apexopt --benchmarks rastrigin --runs 1 --iterations 200`
2. Open `output/plots/rastrigin_dashboard.png`
3. Read [docs/ALGORITHM.md](docs/ALGORITHM.md) — selection rules section
4. Study `apexopt/strategy/adaptive_selector.py` in the source
5. Tweak thresholds in `configs/default.yaml` and re-run

---

## Architecture

```
apexopt/
├── core/           # Population, diversity, convergence, elite memory
├── optimizers/     # DE, ACO, GWO, SA (plugin system)
├── strategy/       # AdaptiveStrategySelector — the brain
├── benchmarks/     # Sphere, Rastrigin, Ackley, Rosenbrock, Griewank, Schwefel
├── visualization/  # Convergence, diversity, heatmaps, dashboards
├── reporting/      # CSV logs, Wilcoxon statistical tests
└── engine.py       # Main orchestration loop
```

**Plugin system:** Add a new optimizer with `@register_optimizer` — zero changes to existing code.

---

## Benchmark Functions

| Function | Bounds | Global Min | Character |
|----------|--------|------------|-----------|
| Sphere | [-5.12, 5.12] | 0 at **0** | Unimodal baseline |
| Rastrigin | [-5.12, 5.12] | 0 at **0** | ~10ⁿ local minima |
| Ackley | [-32.77, 32.77] | 0 at **0** | Deceptive flat region |
| Rosenbrock | [-5, 10] | 0 at **1** | Narrow parabolic valley |
| Griewank | [-600, 600] | 0 at **0** | Multimodal coupling |
| Schwefel | [-500, 500] | 0 at **420.97** | Deceptive global optimum |

---

## Configuration

All parameters are YAML-driven. Key strategy thresholds:

```yaml
strategy:
  diversity_high_threshold: 0.6    # DE trigger
  diversity_low_threshold: 0.3     # ACO trigger
  improvement_threshold: 0.01
  stagnation_limit: 10             # GWO trigger
  min_iterations_before_switch: 5  # Anti-thrashing
  final_refinement_ratio: 0.8    # SA starts at 80%
```

Full defaults: [configs/default.yaml](configs/default.yaml)

---

## Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=apexopt --cov-report=term-missing
```

---

## Citation

If you use ApexOpt in research or teaching, please cite:

```bibtex
@software{apexopt2026,
  author  = {Shiv Ram},
  title   = {ApexOpt: Adaptive Hybrid Evolutionary Optimization Framework},
  year    = {2026},
  url     = {https://github.com/shivramk2205/ApexOpt},
  license = {MIT}
}
```

---

## License

MIT License — Copyright (c) 2026 [Shiv Ram](https://github.com/shivramk2205). See [LICENSE](LICENSE) and [NOTICE](NOTICE).

You are free to use, modify, and distribute this software. Attribution is appreciated.

---

<div align="center">

**⭐ Star this repo if ApexOpt helped you learn adaptive optimization!**

[Report Bug](https://github.com/shivramk2205/ApexOpt/issues) · [Request Feature](https://github.com/shivramk2205/ApexOpt/issues) · [Contribute](CONTRIBUTING.md)

</div>
