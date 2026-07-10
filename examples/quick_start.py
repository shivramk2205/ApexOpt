#!/usr/bin/env python3
"""
ApexOpt Quick Start Example

Run: python examples/quick_start.py
"""

from apexopt import OptimizationEngine, load_config
from apexopt.benchmarks.functions import Rastrigin
from apexopt.visualization.engine import VisualizationEngine


def main() -> None:
    config = load_config(overrides={
        "population": {"size": 40, "dimensions": 10},
        "optimization": {"max_iterations": 150},
    })

    benchmark = Rastrigin()
    dims = config.population.dimensions
    bounds = benchmark.get_bounds(dims)

    print("Running ApexOpt on Rastrigin (10D, 150 iterations)...")
    engine = OptimizationEngine(config, seed=42)
    results = engine.optimize(fitness_fn=benchmark, bounds=bounds)

    print(f"\nBest fitness:  {results['best_fitness']:.6e}")
    print(f"Best position: {results['best_position'][:5]}... (first 5 dims)")
    print(f"Strategy usage: {results['strategy_usage']}")

    viz = VisualizationEngine(output_dir="output/examples")
    paths = viz.generate_all(
        results=results,
        benchmark_name="Rastrigin",
        fitness_fn=benchmark,
        bounds=bounds,
    )
    print(f"\nGenerated {len(paths)} plots in output/examples/")


if __name__ == "__main__":
    main()
