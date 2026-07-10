"""
Grey Wolf Optimizer (GWO) for ApexOpt.

Design Decision: GWO is selected by the adaptive strategy when the population
is near convergence. GWO excels here because:

1. Its hierarchical leadership (alpha, beta, delta) provides directed search
   toward the best-known solutions without the randomness of DE.
2. The linearly decreasing 'a' parameter naturally transitions from
   exploration → exploitation as iterations progress.
3. The encircling mechanism causes wolves to spiral toward prey from
   multiple directions, providing thorough local search near the optimum.

When the strategy selector activates GWO mid-run, the on_switch_in hook
recalibrates the 'a' schedule based on remaining iterations so that the
exploration-to-exploitation ramp is proportional to the time left.

Reference: Mirjalili, S., Mirjalili, S.M., & Lewis, A. (2014).
Grey Wolf Optimizer. Advances in Engineering Software, 69, 46-61.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import register_optimizer

logger = logging.getLogger(__name__)


@register_optimizer
class GreyWolfOptimizer(BaseOptimizer):
    """Grey Wolf Optimizer with adaptive coefficient scheduling.

    The social hierarchy:
        - Alpha (α): Best solution — primary search direction.
        - Beta (β): Second best — secondary search direction.
        - Delta (δ): Third best — tertiary search direction.
        - Omega (ω): All others — followers guided by the leaders.

    Each wolf updates its position as a weighted average of positions
    suggested by alpha, beta, and delta.

    Args:
        dimensions: Search space dimensionality.
        bounds: (lower, upper) bounds arrays.
        rng: NumPy random generator.
        params: Dict with 'a_start', 'a_end'.
    """

    name = "gwo"

    def __init__(
        self,
        dimensions: int,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(dimensions, bounds, rng, params)
        self.a_start: float = self.params.get("a_start", 2.0)
        self.a_end: float = self.params.get("a_end", 0.0)
        self._switch_iteration: int = 0
        self._switch_max_iterations: int = 0

    def on_switch_in(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
    ) -> None:
        """Record switch point to recalibrate the 'a' schedule.

        This ensures the linear decrease of 'a' is proportional to the
        remaining iterations, not the total iterations.
        """
        self._switch_iteration = iteration

    def step(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
        max_iterations: int,
    ) -> np.ndarray:
        """Update wolf positions using the GWO encircling mechanism.

        Algorithm:
        1. Identify alpha, beta, delta (top 3 solutions).
        2. Compute linearly decreasing 'a' coefficient.
        3. For each wolf, compute position update as average of
           positions guided by alpha, beta, and delta.

        Args:
            positions: Current positions (pop_size, dims).
            fitness: Current fitness values (pop_size,).
            iteration: Current iteration.
            max_iterations: Maximum iterations.

        Returns:
            New positions (pop_size, dims).
        """
        pop_size = positions.shape[0]

        # Identify hierarchy: alpha, beta, delta
        sorted_idx = np.argsort(fitness)
        alpha_pos = positions[sorted_idx[0]]
        beta_pos = positions[sorted_idx[1]] if pop_size > 1 else alpha_pos
        delta_pos = positions[sorted_idx[2]] if pop_size > 2 else beta_pos

        # Linearly decrease 'a' based on iteration progress
        # Recalibrated if we switched in mid-run
        remaining = max_iterations - self._switch_iteration
        progress = (iteration - self._switch_iteration) / max(remaining, 1)
        a = self.a_start - (self.a_start - self.a_end) * progress
        a = max(a, self.a_end)  # Clamp to prevent negative values

        new_positions = np.empty_like(positions)

        for i in range(pop_size):
            # Random coefficients for each leader
            # A = 2*a*r1 - a,  C = 2*r2
            r1 = self.rng.random((3, self.dimensions))
            r2 = self.rng.random((3, self.dimensions))

            A = 2.0 * a * r1 - a
            C = 2.0 * r2

            # Position updates guided by alpha, beta, delta
            D_alpha = np.abs(C[0] * alpha_pos - positions[i])
            X1 = alpha_pos - A[0] * D_alpha

            D_beta = np.abs(C[1] * beta_pos - positions[i])
            X2 = beta_pos - A[1] * D_beta

            D_delta = np.abs(C[2] * delta_pos - positions[i])
            X3 = delta_pos - A[2] * D_delta

            # New position: average of the three guided positions
            new_positions[i] = (X1 + X2 + X3) / 3.0

        return new_positions
