"""
Abstract base class for benchmark functions.

Design Decision: Each benchmark encapsulates its own search bounds, known
global optimum (position and value), and dimensionality rules. This makes
benchmarks self-describing — the experiment runner doesn't need external
lookup tables to set bounds or validate results.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseBenchmark(ABC):
    """Abstract benchmark function for optimization testing.

    Subclasses must define the objective function and search space metadata.

    Attributes:
        name: Human-readable name of the benchmark.
        default_bounds: Default (lower, upper) per dimension.
        global_optimum_value: Known optimal fitness value.
        global_optimum_position: Position of the global optimum (if uniform).
    """

    name: str = "base"
    default_bounds: tuple[float, float] = (-100.0, 100.0)
    global_optimum_value: float = 0.0

    @abstractmethod
    def __call__(self, x: np.ndarray) -> float:
        """Evaluate the benchmark function at position x.

        Args:
            x: Position vector of shape (dimensions,).

        Returns:
            Scalar fitness value.
        """
        ...

    def get_bounds(self, dimensions: int) -> tuple[np.ndarray, np.ndarray]:
        """Get search space bounds for the given dimensionality.

        Args:
            dimensions: Number of dimensions.

        Returns:
            Tuple of (lower_bounds, upper_bounds) arrays.
        """
        lb = np.full(dimensions, self.default_bounds[0])
        ub = np.full(dimensions, self.default_bounds[1])
        return lb, ub

    def get_optimum_position(self, dimensions: int) -> np.ndarray:
        """Get the position of the global optimum.

        Args:
            dimensions: Number of dimensions.

        Returns:
            Position array of shape (dimensions,).
        """
        return np.zeros(dimensions)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(bounds={self.default_bounds}, "
            f"optimum={self.global_optimum_value})"
        )
