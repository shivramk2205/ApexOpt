"""
Differential Evolution (DE) optimizer for ApexOpt.

Design Decision: DE is selected by the adaptive strategy when diversity is high
but improvement rate is slow. DE excels here because its mutation operator
(difference vectors between population members) naturally exploits the spread
of the population to generate large, exploratory steps.

Implementation uses DE/rand/1/bin (canonical variant):
    mutant = x_r1 + F * (x_r2 - x_r3)
    trial  = crossover(target, mutant, CR)

The mutation scale F and crossover rate CR are configurable but default
to well-established values (F=0.8, CR=0.9) from the literature (Storn & Price).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import register_optimizer

logger = logging.getLogger(__name__)


@register_optimizer
class DifferentialEvolution(BaseOptimizer):
    """Differential Evolution with DE/rand/1/bin strategy.

    Strengths:
        - Excellent at exploring when population is spread out.
        - Self-adapting step size (difference vectors scale with diversity).
        - Strong on multimodal landscapes.

    Args:
        dimensions: Search space dimensionality.
        bounds: (lower, upper) bounds arrays.
        rng: NumPy random generator.
        params: Dict with keys 'F' (mutation scale), 'CR' (crossover rate),
                'strategy' (mutation strategy name).
    """

    name = "de"

    def __init__(
        self,
        dimensions: int,
        bounds: tuple[np.ndarray, np.ndarray],
        rng: np.random.Generator,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(dimensions, bounds, rng, params)
        self.F: float = self.params.get("F", 0.8)
        self.CR: float = self.params.get("CR", 0.9)
        self.strategy: str = self.params.get("strategy", "rand1bin")

    def step(
        self,
        positions: np.ndarray,
        fitness: np.ndarray,
        iteration: int,
        max_iterations: int,
    ) -> np.ndarray:
        """Generate trial vectors using DE/rand/1/bin mutation and crossover.

        For each population member i:
        1. Select three distinct random indices r1, r2, r3 (all != i).
        2. Create mutant: v = x_r1 + F * (x_r2 - x_r3).
        3. Binomial crossover with target x_i using crossover rate CR.
        4. Guarantee at least one dimension is from the mutant (j_rand).

        Args:
            positions: Current positions (pop_size, dims).
            fitness: Current fitness values (pop_size,).
            iteration: Current iteration.
            max_iterations: Maximum iterations.

        Returns:
            Trial vectors (pop_size, dims).
        """
        pop_size = positions.shape[0]
        trials = np.empty_like(positions)

        for i in range(pop_size):
            # Select three distinct random indices, all different from i
            candidates = list(range(pop_size))
            candidates.remove(i)
            r1, r2, r3 = self.rng.choice(candidates, size=3, replace=False)

            # Mutation: DE/rand/1
            mutant = positions[r1] + self.F * (positions[r2] - positions[r3])

            # Binomial crossover
            j_rand = self.rng.integers(0, self.dimensions)
            trial = positions[i].copy()
            for j in range(self.dimensions):
                if self.rng.random() < self.CR or j == j_rand:
                    trial[j] = mutant[j]

            trials[i] = trial

        return trials
