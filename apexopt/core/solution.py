"""
Solution data class for representing candidate solutions in the search space.

Design Decision: Using a dedicated class rather than raw numpy arrays allows
attaching metadata (source optimizer, generation born) without maintaining
parallel arrays. The __lt__ method enables direct sorting by fitness.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Solution:
    """A candidate solution in the optimization search space.

    Attributes:
        position: Position vector in the search space (n-dimensional).
        fitness: Objective function value at this position. Lower is better.
        source: Name of the optimizer that created this solution.
        generation: Iteration number when this solution was created.
        metadata: Optional dictionary for algorithm-specific data.
    """

    position: np.ndarray
    fitness: float = float("inf")
    source: str = "init"
    generation: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __lt__(self, other: Solution) -> bool:
        """Compare by fitness (lower is better for minimization)."""
        return self.fitness < other.fitness

    def __le__(self, other: Solution) -> bool:
        return self.fitness <= other.fitness

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Solution):
            return NotImplemented
        return self.fitness == other.fitness

    def __hash__(self) -> int:
        return id(self)

    def copy(self) -> Solution:
        """Create a deep copy of this solution."""
        return Solution(
            position=self.position.copy(),
            fitness=self.fitness,
            source=self.source,
            generation=self.generation,
            metadata=self.metadata.copy(),
        )

    @property
    def dimensions(self) -> int:
        """Number of dimensions in the search space."""
        return len(self.position)

    def __repr__(self) -> str:
        return (
            f"Solution(fitness={self.fitness:.6e}, "
            f"source='{self.source}', gen={self.generation})"
        )
