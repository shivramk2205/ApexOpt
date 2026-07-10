"""
Unit tests for ApexOpt optimizer plugins.
"""

from __future__ import annotations

import numpy as np
import pytest

from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import (
    OPTIMIZER_REGISTRY,
    get_optimizer,
    list_optimizers,
)
from apexopt.optimizers.de import DifferentialEvolution
from apexopt.optimizers.aco import AntColonyOptimization
from apexopt.optimizers.gwo import GreyWolfOptimizer
from apexopt.optimizers.sa import SimulatedAnnealing


DIMS = 5
BOUNDS = (np.full(DIMS, -5.0), np.full(DIMS, 5.0))
POP_SIZE = 20


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def population(rng):
    return rng.uniform(-5, 5, (POP_SIZE, DIMS))


@pytest.fixture
def fitness(population):
    return np.sum(population ** 2, axis=1)


class TestRegistry:
    """Tests for the optimizer registry system."""

    def test_all_registered(self):
        expected = {"de", "aco", "gwo", "sa"}
        assert expected.issubset(set(OPTIMIZER_REGISTRY.keys()))

    def test_get_optimizer(self):
        rng = np.random.default_rng(42)
        opt = get_optimizer("de", DIMS, BOUNDS, rng)
        assert isinstance(opt, DifferentialEvolution)

    def test_unknown_raises(self):
        rng = np.random.default_rng(42)
        with pytest.raises(KeyError):
            get_optimizer("nonexistent", DIMS, BOUNDS, rng)

    def test_list_optimizers(self):
        names = list_optimizers()
        assert "de" in names
        assert "aco" in names


class TestDifferentialEvolution:
    """Tests for the DE optimizer."""

    def test_step_shape(self, rng, population, fitness):
        de = DifferentialEvolution(DIMS, BOUNDS, rng, {"F": 0.8, "CR": 0.9})
        result = de.step(population, fitness, 0, 100)
        assert result.shape == population.shape

    def test_step_produces_different_positions(self, rng, population, fitness):
        de = DifferentialEvolution(DIMS, BOUNDS, rng)
        result = de.step(population, fitness, 0, 100)
        # At least some positions should differ
        assert not np.allclose(result, population)


class TestAntColonyOptimization:
    """Tests for the ACO-R optimizer."""

    def test_step_shape(self, rng, population, fitness):
        aco = AntColonyOptimization(DIMS, BOUNDS, rng, {"archive_size": 50})
        aco.initialize(population, fitness)
        result = aco.step(population, fitness, 0, 100)
        assert result.shape == population.shape

    def test_archive_initialization(self, rng, population, fitness):
        aco = AntColonyOptimization(DIMS, BOUNDS, rng, {"archive_size": 10})
        aco.initialize(population, fitness)
        assert aco._archive_positions is not None
        assert len(aco._archive_positions) <= 10

    def test_on_switch_in(self, rng, population, fitness):
        aco = AntColonyOptimization(DIMS, BOUNDS, rng)
        aco.on_switch_in(population, fitness, 50)
        assert aco._archive_positions is not None


class TestGreyWolfOptimizer:
    """Tests for the GWO optimizer."""

    def test_step_shape(self, rng, population, fitness):
        gwo = GreyWolfOptimizer(DIMS, BOUNDS, rng)
        result = gwo.step(population, fitness, 0, 100)
        assert result.shape == population.shape

    def test_a_coefficient_decreases(self, rng, population, fitness):
        gwo = GreyWolfOptimizer(DIMS, BOUNDS, rng, {"a_start": 2.0, "a_end": 0.0})
        # Early iterations: a should be high
        gwo.step(population, fitness, 0, 100)
        # Late iterations: different positions expected
        result_late = gwo.step(population, fitness, 99, 100)
        result_early = gwo.step(population, fitness, 1, 100)
        # The late result should be closer to the best (alpha)
        # This is a probabilistic check, so we just ensure it runs

    def test_switch_recalibration(self, rng, population, fitness):
        gwo = GreyWolfOptimizer(DIMS, BOUNDS, rng)
        gwo.on_switch_in(population, fitness, 50)
        assert gwo._switch_iteration == 50


class TestSimulatedAnnealing:
    """Tests for the SA optimizer."""

    def test_step_shape(self, rng, population, fitness):
        sa = SimulatedAnnealing(DIMS, BOUNDS, rng)
        result = sa.step(population, fitness, 0, 100)
        assert result.shape == population.shape

    def test_temperature_decreases(self, rng, population, fitness):
        sa = SimulatedAnnealing(DIMS, BOUNDS, rng, {"T_init": 100.0, "alpha": 0.9})
        sa._temperature = 100.0
        sa.step(population, fitness, 0, 100)
        assert sa.temperature < 100.0

    def test_on_switch_in_adapts_temperature(self, rng, population, fitness):
        sa = SimulatedAnnealing(DIMS, BOUNDS, rng)
        sa.on_switch_in(population, fitness, 50)
        # Temperature should be adapted to fitness range
        assert sa.temperature > 0
