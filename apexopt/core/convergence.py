"""
Convergence Analyzer for ApexOpt.

Tracks optimization progress through fitness history, improvement rates,
fitness variance, and stagnation detection. These metrics feed directly
into the Adaptive Strategy Selector.

Design Decision: The improvement rate uses a sliding window (default 20
iterations) to smooth out noise. The stagnation counter uses a relative
threshold rather than absolute — an improvement of less than 0.01% of
current best is considered stagnation. This adapts naturally as the
optimizer approaches the optimum.
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np

logger = logging.getLogger(__name__)


class ConvergenceAnalyzer:
    """Tracks convergence metrics for the optimization process.

    Provides improvement rate, stagnation detection, and fitness variance
    to the adaptive strategy selector.

    Args:
        window_size: Number of iterations for the sliding window
            used to compute improvement rate.
        stagnation_threshold: Relative improvement below this value
            counts as stagnation (fraction of current best fitness).
    """

    def __init__(
        self,
        window_size: int = 20,
        stagnation_threshold: float = 1e-4,
    ) -> None:
        self.window_size = window_size
        self.stagnation_threshold = stagnation_threshold

        self._best_history: list[float] = []
        self._mean_history: list[float] = []
        self._variance_history: list[float] = []
        self._improvement_rate_history: list[float] = []
        self._stagnation_count: int = 0
        self._recent_bests: deque[float] = deque(maxlen=window_size)

    def update(self, best_fitness: float, fitness_values: np.ndarray) -> None:
        """Record metrics for the current iteration.

        Args:
            best_fitness: Best fitness value in the current population.
            fitness_values: All fitness values in the current population.
        """
        # Track best fitness history
        self._best_history.append(best_fitness)
        self._mean_history.append(float(np.mean(fitness_values)))
        self._variance_history.append(float(np.var(fitness_values)))
        self._recent_bests.append(best_fitness)

        # Compute improvement rate over the sliding window
        improvement = self._compute_improvement_rate()
        self._improvement_rate_history.append(improvement)

        # Update stagnation counter
        if len(self._best_history) >= 2:
            prev_best = self._best_history[-2]
            curr_best = self._best_history[-1]

            # Relative improvement check
            if abs(prev_best) > 1e-15:
                rel_improvement = abs(prev_best - curr_best) / abs(prev_best)
            else:
                rel_improvement = abs(prev_best - curr_best)

            if rel_improvement < self.stagnation_threshold:
                self._stagnation_count += 1
            else:
                self._stagnation_count = 0

    def _compute_improvement_rate(self) -> float:
        """Compute the rate of improvement over the sliding window.

        Returns:
            Relative improvement rate. Positive means improving.
            0.0 means no improvement or insufficient history.
        """
        if len(self._recent_bests) < 2:
            return 0.0

        oldest = self._recent_bests[0]
        newest = self._recent_bests[-1]

        if abs(oldest) < 1e-15:
            return abs(oldest - newest)

        # Rate = (old - new) / |old| — positive when improving (minimization)
        return (oldest - newest) / abs(oldest)

    @property
    def improvement_rate(self) -> float:
        """Current improvement rate over the sliding window."""
        return self._improvement_rate_history[-1] if self._improvement_rate_history else 0.0

    @property
    def stagnation_count(self) -> int:
        """Number of consecutive iterations without significant improvement."""
        return self._stagnation_count

    @property
    def fitness_variance(self) -> float:
        """Variance of fitness values in the current population."""
        return self._variance_history[-1] if self._variance_history else float("inf")

    @property
    def best_fitness(self) -> float:
        """Current best fitness value."""
        return self._best_history[-1] if self._best_history else float("inf")

    @property
    def best_history(self) -> list[float]:
        """Full history of best fitness values."""
        return self._best_history.copy()

    @property
    def mean_history(self) -> list[float]:
        """Full history of mean fitness values."""
        return self._mean_history.copy()

    @property
    def variance_history(self) -> list[float]:
        """Full history of fitness variance values."""
        return self._variance_history.copy()

    @property
    def improvement_history(self) -> list[float]:
        """Full history of improvement rates."""
        return self._improvement_rate_history.copy()

    def is_converged(self, tolerance: float = 1e-10) -> bool:
        """Check if the optimization has effectively converged.

        Args:
            tolerance: Fitness variance below this is considered converged.

        Returns:
            True if population fitness variance is below tolerance.
        """
        return self.fitness_variance < tolerance

    def reset(self) -> None:
        """Reset the analyzer for a new optimization run."""
        self._best_history.clear()
        self._mean_history.clear()
        self._variance_history.clear()
        self._improvement_rate_history.clear()
        self._stagnation_count = 0
        self._recent_bests.clear()
