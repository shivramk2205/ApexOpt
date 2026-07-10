"""
Unit tests for ApexOpt core components.
"""

from __future__ import annotations

import numpy as np
import pytest

from apexopt.core.solution import Solution
from apexopt.core.population import PopulationManager
from apexopt.core.diversity import DiversityAnalyzer
from apexopt.core.convergence import ConvergenceAnalyzer
from apexopt.core.elite_memory import EliteMemory


# ─── Solution Tests ──────────────────────────────────────────────────────────


class TestSolution:
    """Tests for the Solution data class."""

    def test_create_solution(self):
        sol = Solution(position=np.array([1.0, 2.0, 3.0]), fitness=5.0)
        assert sol.fitness == 5.0
        assert sol.dimensions == 3
        assert sol.source == "init"

    def test_comparison(self):
        a = Solution(position=np.zeros(3), fitness=1.0)
        b = Solution(position=np.zeros(3), fitness=2.0)
        assert a < b
        assert a <= b
        assert not (b < a)

    def test_copy(self):
        sol = Solution(
            position=np.array([1.0, 2.0]),
            fitness=3.0,
            source="de",
            generation=5,
        )
        copy = sol.copy()
        assert copy.fitness == sol.fitness
        assert np.array_equal(copy.position, sol.position)
        # Verify deep copy
        copy.position[0] = 999.0
        assert sol.position[0] == 1.0

    def test_sorting(self):
        sols = [
            Solution(position=np.zeros(2), fitness=3.0),
            Solution(position=np.zeros(2), fitness=1.0),
            Solution(position=np.zeros(2), fitness=2.0),
        ]
        sorted_sols = sorted(sols)
        assert [s.fitness for s in sorted_sols] == [1.0, 2.0, 3.0]


# ─── Population Manager Tests ────────────────────────────────────────────────


class TestPopulationManager:
    """Tests for the PopulationManager."""

    @staticmethod
    def sphere(x: np.ndarray) -> float:
        return float(np.sum(x ** 2))

    def test_initialization(self):
        bounds = (np.full(5, -5.0), np.full(5, 5.0))
        pm = PopulationManager(
            pop_size=20, dimensions=5, bounds=bounds, seed=42,
        )
        pm.initialize(self.sphere)
        assert len(pm.population) == 20
        assert pm.eval_count == 20

    def test_lhs_coverage(self):
        """LHS should give better coverage than random."""
        bounds = (np.full(2, 0.0), np.full(2, 1.0))
        pm = PopulationManager(
            pop_size=10, dimensions=2, bounds=bounds, seed=42,
        )
        pm.initialize(self.sphere)
        positions = pm.get_positions()
        # Check that each row of 10 intervals has a sample
        for d in range(2):
            vals = positions[:, d]
            bins = np.histogram(vals, bins=5)[0]
            # Each bin should have at least 1 (LHS guarantees this)
            assert all(b >= 1 for b in bins)

    def test_bounds_enforcement(self):
        bounds = (np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
        pm = PopulationManager(
            pop_size=5, dimensions=2, bounds=bounds, seed=42,
        )
        out_of_bounds = np.array([[2.0, -3.0], [0.5, 0.5]])
        fixed = pm.enforce_bounds(out_of_bounds)
        assert np.all(fixed >= -1.0)
        assert np.all(fixed <= 1.0)

    def test_evaluate(self):
        bounds = (np.full(3, -5.0), np.full(3, 5.0))
        pm = PopulationManager(
            pop_size=10, dimensions=3, bounds=bounds, seed=42,
        )
        positions = np.random.default_rng(42).uniform(-5, 5, (5, 3))
        solutions = pm.evaluate(positions, self.sphere, "test", 1)
        assert len(solutions) == 5
        assert all(s.source == "test" for s in solutions)

    def test_update_greedy(self):
        bounds = (np.full(2, -5.0), np.full(2, 5.0))
        pm = PopulationManager(
            pop_size=5, dimensions=2, bounds=bounds, seed=42,
        )
        pm.initialize(self.sphere)
        old_best = pm.best.fitness
        # Create a perfect solution
        better = [Solution(position=np.zeros(2), fitness=0.0)]
        pm.update_population(better, selection="greedy")
        assert pm.best.fitness <= old_best

    def test_best_worst(self):
        bounds = (np.full(2, -5.0), np.full(2, 5.0))
        pm = PopulationManager(
            pop_size=10, dimensions=2, bounds=bounds, seed=42,
        )
        pm.initialize(self.sphere)
        assert pm.best.fitness <= pm.worst.fitness


# ─── Diversity Analyzer Tests ────────────────────────────────────────────────


class TestDiversityAnalyzer:
    """Tests for the DiversityAnalyzer."""

    def test_initial_diversity(self):
        da = DiversityAnalyzer()
        positions = np.random.default_rng(42).uniform(-5, 5, (20, 3))
        diversity = da.compute(positions)
        assert diversity > 0
        assert da.diversity_index == 1.0  # Normalized to initial

    def test_collapsed_diversity(self):
        da = DiversityAnalyzer()
        # First call establishes baseline
        positions = np.random.default_rng(42).uniform(-5, 5, (20, 3))
        da.compute(positions)
        # Second call with collapsed population
        collapsed = np.ones((20, 3)) * 0.5
        da.compute(collapsed)
        assert da.diversity_index < 0.1  # Should be near zero

    def test_history_tracking(self):
        da = DiversityAnalyzer()
        for _ in range(5):
            positions = np.random.default_rng(42).uniform(-5, 5, (10, 3))
            da.compute(positions)
        assert len(da.history) == 5

    def test_reset(self):
        da = DiversityAnalyzer()
        positions = np.random.default_rng(42).uniform(-5, 5, (10, 3))
        da.compute(positions)
        da.reset()
        assert len(da.history) == 0
        assert da.diversity_index == 1.0  # Default


# ─── Convergence Analyzer Tests ──────────────────────────────────────────────


class TestConvergenceAnalyzer:
    """Tests for the ConvergenceAnalyzer."""

    def test_improvement_tracking(self):
        ca = ConvergenceAnalyzer(window_size=5)
        fitnesses = [100.0, 90.0, 80.0, 70.0, 60.0]
        for f in fitnesses:
            ca.update(f, np.array([f, f + 10, f + 20]))
        assert ca.improvement_rate > 0  # Should show improvement

    def test_stagnation_detection(self):
        ca = ConvergenceAnalyzer(stagnation_threshold=1e-4)
        # Simulate stagnation
        for _ in range(15):
            ca.update(1.0, np.array([1.0, 1.0, 1.0]))
        assert ca.stagnation_count > 10

    def test_stagnation_resets_on_improvement(self):
        ca = ConvergenceAnalyzer(stagnation_threshold=1e-4)
        for _ in range(5):
            ca.update(1.0, np.array([1.0, 1.0, 1.0]))
        assert ca.stagnation_count > 0
        # Now improve
        ca.update(0.5, np.array([0.5, 0.6, 0.7]))
        assert ca.stagnation_count == 0

    def test_convergence_detection(self):
        ca = ConvergenceAnalyzer()
        ca.update(1.0, np.array([1.0, 1.0, 1.0]))  # Zero variance
        assert ca.is_converged(tolerance=1e-5)

    def test_history(self):
        ca = ConvergenceAnalyzer()
        for i in range(10):
            ca.update(float(10 - i), np.array([float(10 - i)]))
        assert len(ca.best_history) == 10
        assert ca.best_history[-1] == 1.0


# ─── Elite Memory Tests ──────────────────────────────────────────────────────


class TestEliteMemory:
    """Tests for the EliteMemory archive."""

    def test_capacity(self):
        em = EliteMemory(capacity=5)
        solutions = [
            Solution(position=np.array([float(i)]), fitness=float(i))
            for i in range(10)
        ]
        em.update(solutions)
        assert em.size == 5
        assert em.best.fitness == 0.0

    def test_keeps_best(self):
        em = EliteMemory(capacity=3)
        batch1 = [
            Solution(position=np.array([float(i)]), fitness=float(i + 5))
            for i in range(5)
        ]
        em.update(batch1)

        batch2 = [
            Solution(position=np.array([float(i) + 0.1]), fitness=float(i))
            for i in range(5)
        ]
        em.update(batch2)

        # Should have the 3 best overall
        elites = em.get_elites()
        fitnesses = [e.fitness for e in elites]
        assert fitnesses == sorted(fitnesses)
        assert elites[0].fitness == 0.0

    def test_injection(self):
        em = EliteMemory(capacity=5)
        elites = [
            Solution(position=np.array([0.0]), fitness=0.0),
            Solution(position=np.array([0.1]), fitness=0.1),
        ]
        em.update(elites)

        pop = [
            Solution(position=np.array([float(i)]), fitness=float(i + 10))
            for i in range(10)
        ]
        result = em.inject_into_population(pop, ratio=0.1)
        # At least one elite should be in the population
        assert any(s.fitness <= 0.1 for s in result)
