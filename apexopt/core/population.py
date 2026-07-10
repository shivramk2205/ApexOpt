"""
Population Manager for ApexOpt.

Handles population initialization (via Latin Hypercube Sampling for better
coverage than uniform random), fitness evaluation, bounds enforcement,
and provides population snapshots to analyzers.

Design Decision: Latin Hypercube Sampling (LHS) ensures each dimension is
evenly sampled, avoiding clusters and gaps that uniform random initialization
creates. This gives optimizers a better starting distribution.

Bounds enforcement uses a reflection strategy rather than clipping — if a
solution crosses a boundary, it bounces back by the overshoot amount. This
preserves momentum direction information better than hard clipping.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from apexopt.core.solution import Solution

logger = logging.getLogger(__name__)

FitnessFn = Callable[[np.ndarray], float | np.ndarray]


class PopulationManager:
    """Manages the population of candidate solutions.

    Responsible for initialization, evaluation, bounds enforcement,
    and providing population state to other components.

    Args:
        pop_size: Number of solutions in the population.
        dimensions: Dimensionality of the search space.
        bounds: Tuple of (lower_bounds, upper_bounds) arrays.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        pop_size: int,
        dimensions: int,
        bounds: tuple[np.ndarray, np.ndarray],
        seed: int = 42,
    ) -> None:
        self.pop_size = pop_size
        self.dimensions = dimensions
        self.lower_bounds = np.asarray(bounds[0], dtype=np.float64)
        self.upper_bounds = np.asarray(bounds[1], dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.population: list[Solution] = []
        self.eval_count: int = 0

        logger.info(
            "PopulationManager initialized: size=%d, dims=%d",
            pop_size,
            dimensions,
        )

    def initialize(self, fitness_fn: FitnessFn) -> None:
        """Initialize population using Latin Hypercube Sampling.

        LHS divides each dimension into pop_size equal intervals and places
        exactly one sample in each interval, then shuffles across dimensions.
        This ensures uniform marginal distributions.

        Args:
            fitness_fn: Objective function to evaluate initial solutions.
        """
        # Latin Hypercube Sampling
        positions = self._latin_hypercube_sample()
        self.population = []

        for pos in positions:
            fitness = float(fitness_fn(pos))
            self.eval_count += 1
            sol = Solution(
                position=pos,
                fitness=fitness,
                source="init",
                generation=0,
            )
            self.population.append(sol)

        self.population.sort()
        logger.info(
            "Population initialized. Best fitness: %.6e",
            self.population[0].fitness,
        )

    def _latin_hypercube_sample(self) -> np.ndarray:
        """Generate Latin Hypercube samples within bounds.

        Returns:
            Array of shape (pop_size, dimensions) with LHS-distributed positions.
        """
        samples = np.zeros((self.pop_size, self.dimensions))
        for d in range(self.dimensions):
            # Create evenly spaced intervals with random offset within each
            intervals = np.arange(self.pop_size)
            offsets = self.rng.uniform(0, 1, self.pop_size)
            points = (intervals + offsets) / self.pop_size
            self.rng.shuffle(points)
            # Scale to bounds
            samples[:, d] = (
                self.lower_bounds[d]
                + points * (self.upper_bounds[d] - self.lower_bounds[d])
            )
        return samples

    def evaluate(
        self,
        positions: np.ndarray,
        fitness_fn: FitnessFn,
        source: str,
        generation: int,
    ) -> list[Solution]:
        """Evaluate a set of positions and create Solution objects.

        Args:
            positions: Array of shape (n, dimensions) with candidate positions.
            fitness_fn: Objective function.
            source: Name of the optimizer that generated these positions.
            generation: Current iteration number.

        Returns:
            List of evaluated Solution objects.
        """
        # Enforce bounds before evaluation
        positions = self.enforce_bounds(positions)

        solutions = []
        for pos in positions:
            fitness = float(fitness_fn(pos))
            self.eval_count += 1
            sol = Solution(
                position=pos.copy(),
                fitness=fitness,
                source=source,
                generation=generation,
            )
            solutions.append(sol)

        return solutions

    def enforce_bounds(self, positions: np.ndarray) -> np.ndarray:
        """Enforce search space bounds using reflection strategy.

        If a coordinate exceeds a boundary, it is reflected back by the
        overshoot amount. This preserves the direction of motion better
        than simple clipping.

        Works correctly for both 1D (dims,) and 2D (pop_size, dims) inputs.

        Args:
            positions: Array of shape (n, dimensions) or (dimensions,).

        Returns:
            Positions with all coordinates within bounds.
        """
        positions = np.asarray(positions, dtype=np.float64).copy()
        lb = self.lower_bounds
        ub = self.upper_bounds

        # Upper bound reflection
        over_upper = positions > ub
        if np.any(over_upper):
            positions = np.where(over_upper, 2 * ub - positions, positions)

        # Lower bound reflection
        below_lower = positions < lb
        if np.any(below_lower):
            positions = np.where(below_lower, 2 * lb - positions, positions)

        # Final clip as safety net in case double-reflection still violates bounds
        positions = np.clip(positions, lb, ub)
        return positions


    def update_population(
        self,
        new_solutions: list[Solution],
        selection: str = "greedy",
    ) -> None:
        """Update the population with new solutions.

        Args:
            new_solutions: Candidate solutions to potentially include.
            selection: Selection strategy. Options:
                - 'greedy': Replace each member if the new solution is better.
                - 'replace': Replace the entire population.
        """
        if selection == "replace":
            self.population = sorted(new_solutions)[: self.pop_size]
        elif selection == "greedy":
            # One-to-one greedy replacement
            for i in range(min(len(new_solutions), len(self.population))):
                if new_solutions[i].fitness < self.population[i].fitness:
                    self.population[i] = new_solutions[i]
            self.population.sort()
        else:
            raise ValueError(f"Unknown selection strategy: {selection}")

    def get_positions(self) -> np.ndarray:
        """Get the position matrix of the current population.

        Returns:
            Array of shape (pop_size, dimensions).
        """
        return np.array([sol.position for sol in self.population])

    def get_fitness_values(self) -> np.ndarray:
        """Get fitness values of the current population.

        Returns:
            Array of shape (pop_size,).
        """
        return np.array([sol.fitness for sol in self.population])

    @property
    def best(self) -> Solution:
        """Return the best (lowest fitness) solution in the population."""
        return min(self.population)

    @property
    def worst(self) -> Solution:
        """Return the worst (highest fitness) solution in the population."""
        return max(self.population, key=lambda s: s.fitness)

    @property
    def mean_fitness(self) -> float:
        """Return the mean fitness of the population."""
        return float(np.mean(self.get_fitness_values()))
