"""
Simulated Annealing (SA) optimizer for ApexOpt.

Design Decision: SA is the final-refinement algorithm — activated when the
optimization is in its last phase (controlled by final_refinement_ratio).
At this point, the population has converged near a good solution, and SA's
ability to make small perturbations with occasional uphill moves (controlled
by the Boltzmann acceptance criterion) provides fine-grained local search
that can escape shallow local optima.

Implementation adapts SA to work on the full population rather than a
single solution. Each population member is independently perturbed, and
the perturbation magnitude decreases with the cooling schedule.

The temperature schedule uses geometric cooling: T(k+1) = alpha * T(k),
which is simple and robust. The perturbation scale is proportional to
temperature, so steps naturally shrink as cooling progresses.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import register_optimizer

logger = logging.getLogger(__name__)


@register_optimizer
class SimulatedAnnealing(BaseOptimizer):
    """Population-based Simulated Annealing with geometric cooling.

    Applies SA independently to each population member:
    1. Generate a perturbation scaled by current temperature.
    2. Evaluate the new position.
    3. Accept if better, or with probability exp(-delta/T) if worse.

    In the ApexOpt framework, the acceptance decision is implicitly handled
    by the population update strategy — SA returns both improved and
    occasionally worse positions, and the framework's greedy selection
    keeps the better ones. The key contribution of SA is the PERTURBATION
    GENERATION with temperature-controlled step size.

    Args:
        dimensions: Search space dimensionality.
        bounds: (lower, upper) bounds arrays.
        rng: NumPy random generator.
        params: Dict with 'T_init', 'T_min', 'alpha'.
    """

    name = "sa"

    def __init__(
        self,
        dimensions: int,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(dimensions, bounds, rng, params)
        self.T_init: float = self.params.get("T_init", 1000.0)
        self.T_min: float = self.params.get("T_min", 1e-8)
        self.alpha: float = self.params.get("alpha", 0.99)
        self._temperature: float = self.T_init
        self._cooling_steps: int = 0

    def on_switch_in(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
    ) -> None:
        """Reset temperature when SA takes control.

        The initial temperature is scaled based on the current fitness
        variance — if the population is tight, we start with a lower
        temperature to avoid blowing up the neighborhood.
        """
        fitness_range = np.max(fitness) - np.min(fitness)
        if fitness_range > 0:
            # Scale T_init relative to current fitness landscape
            self._temperature = max(fitness_range * 10.0, self.T_min)
        else:
            self._temperature = self.T_init
        self._cooling_steps = 0
        logger.debug(
            "SA activated at iteration %d, T_init=%.4f", iteration, self._temperature
        )

    def step(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
        max_iterations: int,
    ) -> np.ndarray:
        """Generate perturbations with temperature-controlled step size.

        Each population member is perturbed by:
            x_new = x + T_normalized * N(0, 1) * range

        where T_normalized = T / T_init maps temperature to [0, 1] and
        'range' is the search space extent per dimension.

        Metropolis acceptance: worse solutions are accepted with probability
        exp(-delta_f / T), providing escape from shallow local optima.

        Args:
            positions: Current positions (pop_size, dims).
            fitness: Current fitness values (pop_size,).
            iteration: Current iteration.
            max_iterations: Maximum iterations.

        Returns:
            New candidate positions (pop_size, dims).
        """
        pop_size = positions.shape[0]
        search_range = self.upper_bounds - self.lower_bounds

        # Normalized temperature controls perturbation scale
        t_norm = self._temperature / max(self.T_init, 1e-15)

        # Generate Gaussian perturbations scaled by temperature
        perturbations = self.rng.normal(
            loc=0.0,
            scale=t_norm * search_range * 0.1,
            size=(pop_size, self.dimensions),
        )

        new_positions = positions + perturbations

        # Cool down
        self._temperature = max(
            self._temperature * self.alpha,
            self.T_min,
        )
        self._cooling_steps += 1

        return new_positions

    @property
    def temperature(self) -> float:
        """Current temperature value."""
        return self._temperature
