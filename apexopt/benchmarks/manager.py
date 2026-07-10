"""
Benchmark Manager for ApexOpt.

Orchestrates running the optimization engine across multiple benchmark
functions and multiple independent runs, collecting results for
statistical analysis.

Design Decision: The manager is separate from the engine because the engine
optimizes a single function once. The manager handles the outer loops
(multiple benchmarks × multiple runs) and aggregates results, keeping
the engine code focused on the optimization logic.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from apexopt.benchmarks.registry import get_benchmark
from apexopt.benchmarks.base import BaseBenchmark

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Results from a single optimization run on a single benchmark."""
    benchmark_name: str
    run_index: int
    best_fitness: float
    best_position: np.ndarray
    convergence_history: list[float]
    diversity_history: list[float]
    strategy_history: list[str]
    elapsed_seconds: float
    total_evaluations: int
    final_iteration: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResults:
    """Aggregated results for a single benchmark across all runs."""
    benchmark_name: str
    runs: list[RunResult]

    @property
    def best_fitness_values(self) -> np.ndarray:
        return np.array([r.best_fitness for r in self.runs])

    @property
    def mean_best(self) -> float:
        return float(np.mean(self.best_fitness_values))

    @property
    def std_best(self) -> float:
        return float(np.std(self.best_fitness_values))

    @property
    def median_best(self) -> float:
        return float(np.median(self.best_fitness_values))

    @property
    def min_best(self) -> float:
        return float(np.min(self.best_fitness_values))

    @property
    def max_best(self) -> float:
        return float(np.max(self.best_fitness_values))

    @property
    def mean_time(self) -> float:
        return float(np.mean([r.elapsed_seconds for r in self.runs]))

    @property
    def mean_evaluations(self) -> float:
        return float(np.mean([r.total_evaluations for r in self.runs]))


class BenchmarkManager:
    """Manages benchmark experiment execution.

    Runs the optimization engine across multiple benchmark functions
    and collects results for analysis.

    Args:
        benchmark_names: List of benchmark function names to test.
    """

    def __init__(self, benchmark_names: list[str]) -> None:
        self.benchmark_names = benchmark_names
        self.benchmarks: dict[str, BaseBenchmark] = {}
        self.results: dict[str, BenchmarkResults] = {}

        for name in benchmark_names:
            self.benchmarks[name] = get_benchmark(name)

        logger.info(
            "BenchmarkManager initialized with %d benchmarks: %s",
            len(self.benchmarks),
            ", ".join(self.benchmark_names),
        )

    def get_benchmark(self, name: str) -> BaseBenchmark:
        """Get a benchmark by name."""
        return self.benchmarks[name]

    def store_results(
        self,
        benchmark_name: str,
        runs: list[RunResult],
    ) -> BenchmarkResults:
        """Store results for a benchmark.

        Args:
            benchmark_name: Name of the benchmark.
            runs: List of RunResult objects from multiple runs.

        Returns:
            Aggregated BenchmarkResults.
        """
        results = BenchmarkResults(
            benchmark_name=benchmark_name,
            runs=runs,
        )
        self.results[benchmark_name] = results

        logger.info(
            "Benchmark '%s': mean=%.6e ± %.6e, median=%.6e, "
            "best=%.6e, worst=%.6e (%d runs)",
            benchmark_name,
            results.mean_best,
            results.std_best,
            results.median_best,
            results.min_best,
            results.max_best,
            len(runs),
        )
        return results

    def get_all_results(self) -> dict[str, BenchmarkResults]:
        """Return all stored benchmark results."""
        return self.results.copy()
