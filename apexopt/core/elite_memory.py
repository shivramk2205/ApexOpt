"""
Elite Solution Memory for ApexOpt.

Maintains a bounded archive of the best solutions seen across all iterations
and all optimizer phases. Acts as insurance against regression during algorithm
switches and provides a seed pool for anti-stagnation injection.

Design Decision: Using a sorted list (maintained via bisect.insort) rather than
a heap because we frequently need the sorted order for injection and reporting.
The archive size is small (typically 10-50), so O(n) insertion is negligible.
"""

from __future__ import annotations

import bisect
import logging
from typing import Sequence

import numpy as np

from apexopt.core.solution import Solution

logger = logging.getLogger(__name__)


class EliteMemory:
    """Bounded archive of top-k solutions seen during optimization.

    Args:
        capacity: Maximum number of elite solutions to store.
    """

    def __init__(self, capacity: int = 20) -> None:
        self.capacity = capacity
        self._archive: list[Solution] = []
        self._total_updates: int = 0

    def update(self, solutions: Sequence[Solution]) -> int:
        """Merge new solutions into the archive, keeping top-k.

        Only solutions better than the current worst elite (or if archive
        is not full) are inserted.

        Args:
            solutions: Candidate solutions to consider for archival.

        Returns:
            Number of solutions actually added to the archive.
        """
        added = 0
        for sol in solutions:
            if len(self._archive) < self.capacity:
                bisect.insort(self._archive, sol.copy())
                added += 1
            elif sol.fitness < self._archive[-1].fitness:
                # Check for duplicate positions (within tolerance)
                if not self._is_duplicate(sol):
                    self._archive.pop()
                    bisect.insort(self._archive, sol.copy())
                    added += 1

        self._total_updates += 1
        if added > 0:
            logger.debug(
                "Elite memory updated: %d added, archive size=%d, best=%.6e",
                added,
                len(self._archive),
                self._archive[0].fitness,
            )
        return added

    def _is_duplicate(self, sol: Solution, tolerance: float = 1e-10) -> bool:
        """Check if a solution is too close to an existing archive member.

        Args:
            sol: Solution to check.
            tolerance: Minimum Euclidean distance to consider distinct.

        Returns:
            True if a near-duplicate exists in the archive.
        """
        for elite in self._archive:
            dist = float(np.linalg.norm(sol.position - elite.position))
            if dist < tolerance:
                return True
        return False

    def get_elites(self, k: int | None = None) -> list[Solution]:
        """Return the top-k elite solutions (sorted by fitness).

        Args:
            k: Number of elites to return. None returns all.

        Returns:
            List of elite Solution objects (copies).
        """
        elites = self._archive[:k] if k is not None else self._archive[:]
        return [e.copy() for e in elites]

    def inject_into_population(
        self,
        population: list[Solution],
        ratio: float = 0.1,
    ) -> list[Solution]:
        """Replace worst population members with elite solutions.

        Used as an anti-stagnation mechanism — injects diversity from
        historically good solutions back into the population.

        Args:
            population: Current population (will be modified in-place).
            ratio: Fraction of population to replace (0.0 to 1.0).

        Returns:
            Modified population with elites injected.
        """
        if not self._archive:
            return population

        n_inject = max(1, int(len(population) * ratio))
        n_inject = min(n_inject, len(self._archive), len(population))

        # Sort population by fitness (worst last)
        population.sort()

        # Replace worst members with elite copies
        elites = self.get_elites(n_inject)
        for i in range(n_inject):
            population[-(i + 1)] = elites[i]

        population.sort()
        logger.debug("Injected %d elite solutions into population", n_inject)
        return population

    @property
    def best(self) -> Solution | None:
        """Return the best elite solution, or None if archive is empty."""
        return self._archive[0].copy() if self._archive else None

    @property
    def size(self) -> int:
        """Current number of solutions in the archive."""
        return len(self._archive)

    def __len__(self) -> int:
        return len(self._archive)

    def __repr__(self) -> str:
        best_str = f"{self._archive[0].fitness:.6e}" if self._archive else "N/A"
        return (
            f"EliteMemory(size={len(self._archive)}/{self.capacity}, "
            f"best={best_str})"
        )

