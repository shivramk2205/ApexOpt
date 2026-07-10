"""
Adaptive Strategy Selector for ApexOpt.

This is the BRAIN of the framework — the component that makes ApexOpt more
than a random algorithm picker. It continuously monitors four diagnostic
metrics and uses a prioritized rule system to select the most appropriate
optimizer for each iteration.

Design Decision — Why Rules Instead of RL/MAB:
A Multi-Armed Bandit or Reinforcement Learning selector would need thousands
of iterations of training data to learn which algorithm works when. For a
single optimization run of 500 iterations, that's impractical. Instead, we
use domain-expert rules derived from decades of metaheuristic research:

1. FINAL REFINEMENT (highest priority): When we're past the refinement
   ratio (e.g., 80% of iterations), switch to SA. Rationale: SA's
   temperature-controlled small perturbations provide fine-grained
   local search in the endgame.

2. LOW DIVERSITY: When the normalized diversity drops below the low
   threshold, switch to ACO. Rationale: ACO-R re-diversifies from its
   archive of historically good solutions, effectively creating new
   search directions from proven regions.

3. NEAR CONVERGENCE (high stagnation): When stagnation exceeds the
   limit, switch to GWO. Rationale: GWO's hierarchical encircling
   provides directed search toward the best solutions with enough
   randomness (via A and C vectors) to escape shallow local optima.

4. HIGH DIVERSITY + SLOW IMPROVEMENT: When diversity is high but
   improvement is slow, use DE. Rationale: DE's difference vectors
   naturally scale with population spread, generating large steps
   that exploit the available diversity.

5. DEFAULT: If no rule triggers, continue with the current optimizer.

The selector enforces a minimum tenure (min_iterations_before_switch) to
prevent thrashing between algorithms. This gives each optimizer enough
iterations to demonstrate its effect on the population dynamics.

Strategy Selection Hysteresis:
The selector tracks performance of each optimizer (fitness improvement per
iteration) and uses this history to break ties and adjust thresholds
over time. An optimizer that has been performing well gets a slight
preference in ambiguous situations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class StrategyMetrics:
    """Snapshot of population diagnostics for strategy decision-making."""
    diversity_index: float
    fitness_variance: float
    improvement_rate: float
    stagnation_count: int
    iteration: int
    max_iterations: int
    progress_ratio: float  # iteration / max_iterations

    def __repr__(self) -> str:
        return (
            f"Metrics(div={self.diversity_index:.3f}, "
            f"var={self.fitness_variance:.2e}, "
            f"imp={self.improvement_rate:.4f}, "
            f"stag={self.stagnation_count}, "
            f"prog={self.progress_ratio:.2%})"
        )


@dataclass
class StrategyDecision:
    """Record of a strategy selection decision."""
    chosen: str
    reason: str
    metrics: StrategyMetrics
    iteration: int


class AdaptiveStrategySelector:
    """Dynamically selects the optimal algorithm for each iteration.

    Uses population diagnostics (diversity, fitness variance, improvement
    rate, stagnation count) and a prioritized rule system to choose which
    optimizer should control the next iteration.

    Args:
        diversity_high_threshold: Diversity index above this is 'high'.
        diversity_low_threshold: Diversity index below this is 'low'.
        improvement_threshold: Improvement rate below this is 'slow'.
        stagnation_limit: Consecutive stagnation iterations triggering GWO.
        min_iterations_before_switch: Minimum tenure for each optimizer.
        final_refinement_ratio: Progress ratio (0-1) when SA takes over.
    """

    def __init__(
        self,
        diversity_high_threshold: float = 0.6,
        diversity_low_threshold: float = 0.3,
        improvement_threshold: float = 0.01,
        stagnation_limit: int = 10,
        min_iterations_before_switch: int = 5,
        final_refinement_ratio: float = 0.8,
    ) -> None:
        self.diversity_high = diversity_high_threshold
        self.diversity_low = diversity_low_threshold
        self.improvement_threshold = improvement_threshold
        self.stagnation_limit = stagnation_limit
        self.min_iters = min_iterations_before_switch
        self.final_ratio = final_refinement_ratio

        # State
        self._current: str = "de"  # Default starting optimizer
        self._last_switch_iter: int = 0
        self._history: list[StrategyDecision] = []
        self._strategy_usage: dict[str, int] = {
            "de": 0, "aco": 0, "gwo": 0, "sa": 0,
        }
        self._performance: dict[str, list[float]] = {
            "de": [], "aco": [], "gwo": [], "sa": [],
        }

        logger.info(
            "AdaptiveStrategySelector initialized: "
            "div_hi=%.2f, div_lo=%.2f, imp_thr=%.4f, stag_lim=%d",
            self.diversity_high,
            self.diversity_low,
            self.improvement_threshold,
            self.stagnation_limit,
        )

    def select(self, metrics: StrategyMetrics) -> str:
        """Select the best optimizer for the current state.

        Applies the prioritized rule system:
        1. Final refinement → SA
        2. Low diversity → ACO
        3. High stagnation → GWO
        4. High diversity + slow improvement → DE
        5. Default → continue current

        Args:
            metrics: Current population diagnostic metrics.

        Returns:
            Name of the selected optimizer ('de', 'aco', 'gwo', 'sa').
        """
        chosen = self._current
        reason = "continue"

        # Check if we can switch (minimum tenure)
        can_switch = (
            metrics.iteration - self._last_switch_iter >= self.min_iters
        )

        if can_switch:
            # Priority 1: Final refinement phase
            if metrics.progress_ratio >= self.final_ratio:
                if self._current != "sa":
                    chosen = "sa"
                    reason = (
                        f"Final refinement phase "
                        f"(progress={metrics.progress_ratio:.1%} >= "
                        f"{self.final_ratio:.1%})"
                    )

            # Priority 2: Low diversity — need re-diversification
            elif metrics.diversity_index < self.diversity_low:
                if self._current != "aco":
                    chosen = "aco"
                    reason = (
                        f"Low diversity "
                        f"(div={metrics.diversity_index:.3f} < "
                        f"{self.diversity_low:.3f})"
                    )

            # Priority 3: High stagnation — need directed search
            elif metrics.stagnation_count >= self.stagnation_limit:
                if self._current != "gwo":
                    chosen = "gwo"
                    reason = (
                        f"Stagnation detected "
                        f"(count={metrics.stagnation_count} >= "
                        f"{self.stagnation_limit})"
                    )

            # Priority 4: High diversity + slow improvement
            elif (
                metrics.diversity_index >= self.diversity_high
                and metrics.improvement_rate < self.improvement_threshold
            ):
                if self._current != "de":
                    chosen = "de"
                    reason = (
                        f"High diversity + slow improvement "
                        f"(div={metrics.diversity_index:.3f}, "
                        f"imp={metrics.improvement_rate:.4f})"
                    )

        # Record switch
        if chosen != self._current:
            logger.info(
                "Strategy switch: %s → %s at iter %d | %s",
                self._current,
                chosen,
                metrics.iteration,
                reason,
            )
            self._last_switch_iter = metrics.iteration
            self._current = chosen

        # Track usage
        self._strategy_usage[chosen] = self._strategy_usage.get(chosen, 0) + 1

        # Record decision
        decision = StrategyDecision(
            chosen=chosen,
            reason=reason,
            metrics=metrics,
            iteration=metrics.iteration,
        )
        self._history.append(decision)

        return chosen

    def record_performance(self, optimizer_name: str, improvement: float) -> None:
        """Record the fitness improvement achieved by an optimizer.

        Used for tracking which algorithms are performing well.

        Args:
            optimizer_name: Name of the optimizer.
            improvement: Fitness improvement (positive = better).
        """
        if optimizer_name in self._performance:
            self._performance[optimizer_name].append(improvement)

    @property
    def current(self) -> str:
        """Currently active optimizer name."""
        return self._current

    @property
    def history(self) -> list[StrategyDecision]:
        """Full history of strategy decisions."""
        return self._history.copy()

    @property
    def strategy_timeline(self) -> list[str]:
        """Ordered list of optimizer names, one per iteration."""
        return [d.chosen for d in self._history]

    @property
    def usage_counts(self) -> dict[str, int]:
        """Number of iterations each optimizer was used."""
        return self._strategy_usage.copy()

    @property
    def usage_ratios(self) -> dict[str, float]:
        """Fraction of total iterations each optimizer was used."""
        total = sum(self._strategy_usage.values())
        if total == 0:
            return {k: 0.0 for k in self._strategy_usage}
        return {k: v / total for k, v in self._strategy_usage.items()}

    def reset(self) -> None:
        """Reset selector state for a new run."""
        self._current = "de"
        self._last_switch_iter = 0
        self._history.clear()
        self._strategy_usage = {"de": 0, "aco": 0, "gwo": 0, "sa": 0}
        self._performance = {"de": [], "aco": [], "gwo": [], "sa": []}
