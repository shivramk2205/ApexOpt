"""
Unit tests for benchmarks, strategy selector, config, and engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from apexopt.benchmarks.functions import (
    Sphere, Rastrigin, Ackley, Rosenbrock, Griewank, Schwefel,
)
from apexopt.benchmarks.registry import get_benchmark, list_benchmarks
from apexopt.strategy.adaptive_selector import (
    AdaptiveStrategySelector,
    StrategyMetrics,
)
from apexopt.config import load_config, ApexOptConfig
from apexopt.engine import OptimizationEngine


# ─── Benchmark Tests ─────────────────────────────────────────────────────────


class TestBenchmarkFunctions:
    """Tests for benchmark function correctness."""

    @pytest.mark.parametrize("BenchClass,optimum_pos,expected_val", [
        (Sphere, np.zeros(10), 0.0),
        (Rastrigin, np.zeros(10), 0.0),
        (Ackley, np.zeros(10), 0.0),
        (Rosenbrock, np.ones(10), 0.0),
        (Griewank, np.zeros(10), 0.0),
    ])
    def test_global_optimum(self, BenchClass, optimum_pos, expected_val):
        bench = BenchClass()
        result = bench(optimum_pos)
        assert abs(result - expected_val) < 1e-6, (
            f"{bench.name}: f(optimum)={result}, expected {expected_val}"
        )

    def test_schwefel_optimum(self):
        bench = Schwefel()
        x = np.full(10, 420.9687)
        result = bench(x)
        assert result < 1.0  # Close to zero but not exactly due to truncation

    @pytest.mark.parametrize("name", [
        "sphere", "rastrigin", "ackley", "rosenbrock", "griewank", "schwefel",
    ])
    def test_registry_lookup(self, name):
        bench = get_benchmark(name)
        assert bench.name == name

    def test_bounds(self):
        bench = Sphere()
        lb, ub = bench.get_bounds(5)
        assert lb.shape == (5,)
        assert ub.shape == (5,)
        assert np.all(lb < ub)

    def test_list_benchmarks(self):
        names = list_benchmarks()
        assert len(names) >= 6


# ─── Strategy Selector Tests ────────────────────────────────────────────────


class TestAdaptiveStrategySelector:
    """Tests for the adaptive strategy selector logic."""

    def _make_metrics(self, **kwargs) -> StrategyMetrics:
        defaults = {
            "diversity_index": 0.5,
            "fitness_variance": 1.0,
            "improvement_rate": 0.05,
            "stagnation_count": 0,
            "iteration": 50,
            "max_iterations": 500,
            "progress_ratio": 0.1,
        }
        defaults.update(kwargs)
        return StrategyMetrics(**defaults)

    def test_final_refinement_selects_sa(self):
        selector = AdaptiveStrategySelector(final_refinement_ratio=0.8)
        # Skip past min tenure
        for i in range(6):
            selector.select(self._make_metrics(
                iteration=i, progress_ratio=i / 500
            ))
        # Now trigger final refinement
        result = selector.select(self._make_metrics(
            iteration=450, progress_ratio=0.9
        ))
        assert result == "sa"

    def test_low_diversity_selects_aco(self):
        selector = AdaptiveStrategySelector(
            diversity_low_threshold=0.3,
            min_iterations_before_switch=1,
        )
        selector.select(self._make_metrics(iteration=0))
        result = selector.select(self._make_metrics(
            diversity_index=0.1,
            iteration=5,
        ))
        assert result == "aco"

    def test_stagnation_selects_gwo(self):
        selector = AdaptiveStrategySelector(
            stagnation_limit=10,
            min_iterations_before_switch=1,
        )
        selector.select(self._make_metrics(iteration=0))
        result = selector.select(self._make_metrics(
            stagnation_count=15,
            iteration=5,
        ))
        assert result == "gwo"

    def test_high_diversity_slow_improvement_selects_de(self):
        selector = AdaptiveStrategySelector(
            diversity_high_threshold=0.6,
            improvement_threshold=0.01,
            min_iterations_before_switch=1,
        )
        # Force away from de first
        selector._current = "aco"
        selector._last_switch_iter = 0
        result = selector.select(self._make_metrics(
            diversity_index=0.8,
            improvement_rate=0.001,
            iteration=5,
        ))
        assert result == "de"

    def test_min_tenure_prevents_switching(self):
        selector = AdaptiveStrategySelector(
            min_iterations_before_switch=10,
        )
        selector.select(self._make_metrics(iteration=0))
        # Should NOT switch within 10 iterations
        result = selector.select(self._make_metrics(
            diversity_index=0.1,  # Would normally trigger ACO
            iteration=3,
        ))
        assert result == "de"  # Should stay on de

    def test_usage_tracking(self):
        selector = AdaptiveStrategySelector(min_iterations_before_switch=0)
        for i in range(10):
            selector.select(self._make_metrics(iteration=i))
        assert sum(selector.usage_counts.values()) == 10

    def test_reset(self):
        selector = AdaptiveStrategySelector()
        selector.select(self._make_metrics(iteration=0))
        selector.reset()
        assert selector.current == "de"
        assert sum(selector.usage_counts.values()) == 0


# ─── Config Tests ────────────────────────────────────────────────────────────


class TestConfig:
    """Tests for configuration loading."""

    def test_default_config(self):
        config = load_config()
        assert isinstance(config, ApexOptConfig)
        assert config.population.size == 50
        assert config.optimization.max_iterations == 500

    def test_override(self):
        config = load_config(overrides={
            "population": {"size": 100},
            "optimization": {"max_iterations": 200},
        })
        assert config.population.size == 100
        assert config.optimization.max_iterations == 200

    def test_benchmarks_list(self):
        config = load_config()
        assert "sphere" in config.benchmarks
        assert len(config.benchmarks) == 6


# ─── Engine Integration Test ────────────────────────────────────────────────


class TestEngine:
    """Integration test for the optimization engine."""

    def test_sphere_optimization(self):
        """The engine should optimize the sphere function to near zero."""
        config = load_config(overrides={
            "population": {"size": 30, "dimensions": 5},
            "optimization": {"max_iterations": 100},
            "experiment": {"seed": 42},
        })
        engine = OptimizationEngine(config)
        bench = Sphere()
        bounds = bench.get_bounds(5)

        results = engine.optimize(fitness_fn=bench, bounds=bounds)

        assert results["best_fitness"] < 1.0  # Should get close
        assert len(results["convergence_history"]) > 0
        assert len(results["strategy_history"]) > 0
        assert results["total_evaluations"] > 0

    def test_callback(self):
        """Callback should be called each iteration."""
        config = load_config(overrides={
            "population": {"size": 10, "dimensions": 3},
            "optimization": {"max_iterations": 20},
        })
        engine = OptimizationEngine(config)
        bench = Sphere()
        bounds = bench.get_bounds(3)

        callback_log = []
        def my_callback(iteration, info):
            callback_log.append(info)

        engine.optimize(fitness_fn=bench, bounds=bounds, callback=my_callback)
        assert len(callback_log) == 20

    def test_strategy_switches_happen(self):
        """Over enough iterations, the selector should switch strategies."""
        config = load_config(overrides={
            "population": {"size": 30, "dimensions": 10},
            "optimization": {"max_iterations": 300},
            "strategy": {
                "min_iterations_before_switch": 3,
                "stagnation_limit": 5,
            },
        })
        engine = OptimizationEngine(config)
        bench = Rastrigin()
        bounds = bench.get_bounds(10)

        results = engine.optimize(fitness_fn=bench, bounds=bounds)
        unique_strategies = set(results["strategy_history"])
        # Should use more than one strategy
        assert len(unique_strategies) >= 2, (
            f"Only used strategies: {unique_strategies}"
        )
