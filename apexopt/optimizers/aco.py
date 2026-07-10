"""
Continuous Ant Colony Optimization (ACO-R) for ApexOpt.

Design Decision: Classical ACO works on discrete/combinatorial problems.
For continuous optimization, we use the ACO-R variant (Socha & Dorigo, 2008)
which maintains a solution archive sorted by quality and constructs new
solutions by sampling from a Gaussian kernel mixture centered on archived
solutions.

The selector triggers ACO when diversity is LOW. ACO-R excels here because:
1. The archive preserves information about promising regions.
2. The Gaussian sampling generates new solutions NEAR good solutions but
   with controlled spread, effectively re-diversifying from known good areas.
3. Weight-based sampling biases toward the best archive members while still
   allowing exploration through the kernel bandwidth.

Key parameters:
- q: Locality of search (smaller q → more greedy, larger q → more uniform).
- xi: Convergence speed (scales the standard deviation of the kernels).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import register_optimizer

logger = logging.getLogger(__name__)


@register_optimizer
class AntColonyOptimization(BaseOptimizer):
    """ACO-R: Continuous Ant Colony Optimization via Gaussian kernel mixture.

    Maintains a sorted solution archive and constructs new solutions by:
    1. Selecting an archive member using rank-based weights.
    2. Sampling each dimension from a Gaussian centered on that member.
    3. The Gaussian std is the mean distance to other archive members in
       that dimension, scaled by the convergence parameter xi.

    Strengths:
        - Re-diversifies from known-good regions when diversity is low.
        - Archive acts as long-term memory across iterations.
        - Naturally balances exploitation (low q) and exploration (high q).

    Args:
        dimensions: Search space dimensionality.
        bounds: (lower, upper) bounds arrays.
        rng: NumPy random generator.
        params: Dict with 'archive_size', 'q', 'xi'.
    """

    name = "aco"

    def __init__(
        self,
        dimensions: int,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(dimensions, bounds, rng, params)
        self.archive_size: int = self.params.get("archive_size", 50)
        self.q: float = self.params.get("q", 0.5)
        self.xi: float = self.params.get("xi", 0.85)

        # Internal archive: sorted list of (position, fitness) tuples
        self._archive_positions: np.ndarray | None = None
        self._archive_fitness: np.ndarray | None = None
        self._weights: np.ndarray | None = None

    def initialize(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
    ) -> None:
        """Seed the archive with the initial population."""
        self._update_archive(positions, fitness)

    def on_switch_in(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
    ) -> None:
        """Re-seed the archive with the current population state."""
        self._update_archive(positions, fitness)

    def _update_archive(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
    ) -> None:
        """Update the solution archive by merging with new solutions.

        Keeps the top `archive_size` solutions sorted by fitness.
        """
        if self._archive_positions is not None:
            all_pos = np.vstack([self._archive_positions, positions])
            all_fit = np.concatenate([self._archive_fitness, fitness])
        else:
            all_pos = positions.copy()
            all_fit = fitness.copy()

        # Sort by fitness and keep top archive_size
        sorted_idx = np.argsort(all_fit)[: self.archive_size]
        self._archive_positions = all_pos[sorted_idx].copy()
        self._archive_fitness = all_fit[sorted_idx].copy()

        # Compute rank-based Gaussian weights
        k = len(self._archive_fitness)
        ranks = np.arange(1, k + 1)
        self._weights = (
            1.0
            / (self.q * k * np.sqrt(2.0 * np.pi))
            * np.exp(-0.5 * ((ranks - 1.0) / (self.q * k)) ** 2)
        )
        self._weights /= self._weights.sum()

    def step(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
        max_iterations: int,
    ) -> np.ndarray:
        """Construct new solutions via Gaussian kernel sampling.

        For each new ant (solution):
        1. Select an archive member l using rank-based probability weights.
        2. For each dimension j, sample from N(archive_l_j, sigma_l_j).
        3. sigma is the mean absolute distance from archive_l_j to all other
           archive members in dimension j, scaled by xi.

        Args:
            positions: Current population (pop_size, dims).
            fitness: Current fitness values.
            iteration: Current iteration.
            max_iterations: Maximum iterations.

        Returns:
            New candidate positions (pop_size, dims).
        """
        # Ensure archive is initialized
        if self._archive_positions is None:
            self._update_archive(positions, fitness)
        else:
            # Merge current population into archive
            self._update_archive(positions, fitness)

        pop_size = positions.shape[0]
        k = len(self._archive_positions)
        new_positions = np.empty((pop_size, self.dimensions))

        for i in range(pop_size):
            # Select an archive member using rank-based weights
            l_idx = self.rng.choice(k, p=self._weights)
            selected = self._archive_positions[l_idx]

            # Compute per-dimension standard deviation
            # sigma_j = xi * sum(|archive_m_j - selected_j|) / (k - 1)
            diffs = np.abs(self._archive_positions - selected)
            if k > 1:
                sigma = self.xi * np.sum(diffs, axis=0) / (k - 1)
            else:
                # Fallback: use a fraction of the search space range
                sigma = self.xi * 0.1 * (self.upper_bounds - self.lower_bounds)

            # Ensure minimum sigma to prevent collapse
            min_sigma = 1e-10 * (self.upper_bounds - self.lower_bounds)
            sigma = np.maximum(sigma, min_sigma)

            # Sample new position from Gaussian kernel
            new_positions[i] = self.rng.normal(loc=selected, scale=sigma)

        return new_positions
