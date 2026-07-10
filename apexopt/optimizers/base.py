"""
Abstract base class for all optimization algorithms in ApexOpt.

Design Decision: The plugin interface is intentionally minimal — every optimizer
must implement exactly one method: `step()`. This takes the current population
state and returns new candidate positions. The optimizer does NOT manage the
population itself (that's the PopulationManager's job). This separation means:

1. Optimizers are stateless with respect to the population — they only receive
   positions and fitness values, and return new positions.
2. The framework handles evaluation, bounds enforcement, and selection.
3. New optimizers can be added by subclassing and registering, without modifying
   any existing code (Open-Closed Principle).

Each optimizer receives a numpy RNG instance (not a seed integer) so that
reproducibility is managed at the framework level while allowing each
optimizer to use independent random streams.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseOptimizer(ABC):
    """Abstract base class for optimization algorithms.

    All optimizers in the ApexOpt plugin system must inherit from this class
    and implement the `step()` method.

    Args:
        dimensions: Number of search space dimensions.
        bounds: Tuple of (lower_bounds, upper_bounds) arrays.
        rng: NumPy random generator for reproducibility.
        params: Algorithm-specific parameters from the config.
    """

    name: str = "base"

    def __init__(
        self,
        dimensions: int,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.dimensions = dimensions
        self.lower_bounds = np.asarray(bounds[0], dtype=np.float64)
        self.upper_bounds = np.asarray(bounds[1], dtype=np.float64)
        self.rng = rng
        self.params = params or {}

    @abstractmethod
    def step(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
        max_iterations: int,
    ) -> np.ndarray:
        """Generate new candidate positions from the current population.

        This is the only method an optimizer needs to implement. It receives
        the current population state and returns new candidate positions.
        Bounds enforcement is handled by the framework.

        Args:
            positions: Current population positions, shape (pop_size, dims).
            fitness: Current fitness values, shape (pop_size,).
            iteration: Current iteration number (0-indexed).
            max_iterations: Total number of planned iterations.

        Returns:
            New candidate positions, shape (pop_size, dims).
        """
        ...

    def initialize(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
    ) -> None:
        """Optional hook called once before the first iteration.

        Override this to set up algorithm-specific state (e.g., pheromone
        matrices, temperature schedules).

        Args:
            positions: Initial population positions.
            fitness: Initial fitness values.
        """

    def on_switch_in(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
    ) -> None:
        """Optional hook called when this optimizer is selected by the
        adaptive strategy selector.

        Allows the optimizer to adapt its internal state to the current
        population when taking over from another algorithm.

        Args:
            positions: Current population positions.
            fitness: Current fitness values.
            iteration: Current iteration number.
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(dims={self.dimensions})"
