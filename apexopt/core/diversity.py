"""
Diversity Analyzer for ApexOpt.

Measures the spread of solutions in the search space using multiple metrics.
The normalized diversity index (ratio to initial diversity) is the primary
metric used by the Adaptive Strategy Selector.

Design Decision: Normalizing diversity to the initial value makes the metric
comparable across problems with different dimensionalities and search space
volumes. A value of 1.0 means "spread like at initialization," 0.0 means
"completely collapsed to a single point."
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class DiversityAnalyzer:
    """Analyzes population diversity using multiple distance-based metrics.

    Tracks diversity history over iterations and provides a normalized
    diversity index for the adaptive strategy selector.
    """

    def __init__(self) -> None:
        self._initial_diversity: float | None = None
        self._history: list[float] = []
        self._dimension_variance_history: list[np.ndarray] = []

    def compute(self, positions: np.ndarray) -> float:
        """Compute the mean pairwise Euclidean distance of the population.

        For efficiency, uses the identity:
            mean_pairwise_dist = sqrt(2 * (mean(||x||^2) - ||mean(x)||^2))
        which avoids O(n^2) pairwise computation for large populations.

        For small populations (< 200), we compute exact pairwise distances.

        Args:
            positions: Array of shape (pop_size, dimensions).

        Returns:
            Mean pairwise Euclidean distance.
        """
        n = positions.shape[0]

        if n < 200:
            # Exact pairwise computation
            diffs = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
            distances = np.sqrt(np.sum(diffs ** 2, axis=-1))
            # Get upper triangle (exclude diagonal)
            triu_indices = np.triu_indices(n, k=1)
            mean_dist = float(np.mean(distances[triu_indices]))
        else:
            # Approximate using variance decomposition
            mean_sq_norm = float(np.mean(np.sum(positions ** 2, axis=1)))
            mean_pos = np.mean(positions, axis=0)
            sq_norm_mean = float(np.sum(mean_pos ** 2))
            mean_dist = np.sqrt(max(0.0, 2.0 * (mean_sq_norm - sq_norm_mean)))

        # Set initial diversity on first call
        if self._initial_diversity is None:
            self._initial_diversity = mean_dist
            logger.info("Initial diversity established: %.6f", mean_dist)

        self._history.append(mean_dist)
        self._dimension_variance_history.append(np.var(positions, axis=0))

        return mean_dist

    @property
    def diversity_index(self) -> float:
        """Normalized diversity: ratio of current to initial diversity.

        Returns:
            Value between 0.0 (collapsed) and ~1.0+ (initial spread).
            Returns 1.0 if no measurements have been taken.
        """
        if not self._history or self._initial_diversity is None:
            return 1.0
        if self._initial_diversity < 1e-15:
            return 0.0
        return self._history[-1] / self._initial_diversity

    @property
    def current_diversity(self) -> float:
        """Raw (unnormalized) diversity value from last computation."""
        return self._history[-1] if self._history else 0.0

    @property
    def history(self) -> list[float]:
        """Full history of diversity measurements."""
        return self._history.copy()

    @property
    def dimension_variance(self) -> np.ndarray | None:
        """Per-dimension variance from the last computation."""
        if self._dimension_variance_history:
            return self._dimension_variance_history[-1].copy()
        return None

    def reset(self) -> None:
        """Reset the analyzer for a new optimization run."""
        self._initial_diversity = None
        self._history.clear()
        self._dimension_variance_history.clear()
