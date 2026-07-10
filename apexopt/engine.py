"""
Core Optimization Engine for ApexOpt.

This is the central orchestrator that wires together all components:
PopulationManager, DiversityAnalyzer, ConvergenceAnalyzer, EliteMemory,
AdaptiveStrategySelector, and the optimizer plugins.

Design Decision: The engine follows a single-responsibility loop:
    1. Compute diagnostics (diversity, convergence metrics).
    2. Ask the strategy selector which optimizer to use.
    3. Run the selected optimizer to generate new candidates.
    4. Evaluate and update the population.
    5. Update the elite memory.
    6. Record history for visualization.

The engine does NOT know the details of any specific optimizer — it
interacts with all of them through the BaseOptimizer interface. This
means adding a new optimizer requires zero changes to the engine code.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np

from apexopt.config import ApexOptConfig
from apexopt.core.solution import Solution
from apexopt.core.population import PopulationManager
from apexopt.core.diversity import DiversityAnalyzer
from apexopt.core.convergence import ConvergenceAnalyzer
from apexopt.core.elite_memory import EliteMemory
from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import get_optimizer
from apexopt.strategy.adaptive_selector import (
    AdaptiveStrategySelector,
    StrategyMetrics,
)

logger = logging.getLogger(__name__)


class OptimizationEngine:
    """Central optimization engine that orchestrates all components.

    Manages the optimization loop, adaptive strategy selection, and
    history tracking for a single optimization run.

    Args:
        config: Validated ApexOptConfig instance.
        seed: Random seed (overrides config seed if provided).
    """

    def __init__(
        self,
        config: ApexOptConfig,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.seed = seed if seed is not None else config.experiment.seed

        # Core components (initialized in optimize())
        self._population_mgr: PopulationManager | None = None
        self._diversity: DiversityAnalyzer | None = None
        self._convergence: ConvergenceAnalyzer | None = None
        self._elite_memory: EliteMemory | None = None
        self._selector: AdaptiveStrategySelector | None = None
        self._optimizers: dict[str, BaseOptimizer] = {}

        # Run history
        self._convergence_history: list[float] = []
        self._diversity_history: list[float] = []
        self._strategy_history: list[str] = []
        self._mean_fitness_history: list[float] = []
        self._population_snapshots: list[np.ndarray] = []

    def optimize(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        bounds: tuple[np.ndarray, np.ndarray],
        callback: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run the full adaptive optimization loop.

        Args:
            fitness_fn: Objective function to minimize.
            bounds: (lower_bounds, upper_bounds) for the search space.
            callback: Optional function called after each iteration with
                (iteration, info_dict).

        Returns:
            Dictionary with optimization results including best solution,
            convergence history, strategy timeline, etc.
        """
        cfg = self.config
        max_iter = cfg.optimization.max_iterations
        pop_size = cfg.population.size
        dims = cfg.population.dimensions

        logger.info(
            "Starting optimization: pop=%d, dims=%d, max_iter=%d, seed=%d",
            pop_size, dims, max_iter, self.seed,
        )

        # Initialize RNG tree — each optimizer gets its own stream
        master_rng = np.random.default_rng(self.seed)
        child_seeds = master_rng.integers(0, 2**31, size=10)

        # Initialize components
        self._population_mgr = PopulationManager(
            pop_size=pop_size,
            dimensions=dims,
            bounds=bounds,
            seed=int(child_seeds[0]),
        )
        self._diversity = DiversityAnalyzer()
        self._convergence = ConvergenceAnalyzer(
            window_size=20,
            stagnation_threshold=1e-4,
        )
        self._elite_memory = EliteMemory(
            capacity=cfg.elite_memory.capacity,
        )
        self._selector = AdaptiveStrategySelector(
            diversity_high_threshold=cfg.strategy.diversity_high_threshold,
            diversity_low_threshold=cfg.strategy.diversity_low_threshold,
            improvement_threshold=cfg.strategy.improvement_threshold,
            stagnation_limit=cfg.strategy.stagnation_limit,
            min_iterations_before_switch=cfg.strategy.min_iterations_before_switch,
            final_refinement_ratio=cfg.strategy.final_refinement_ratio,
        )

        # Initialize optimizers
        optimizer_configs = {
            "de": cfg.optimizers.de.model_dump(),
            "aco": cfg.optimizers.aco.model_dump(),
            "gwo": cfg.optimizers.gwo.model_dump(),
            "sa": cfg.optimizers.sa.model_dump(),
        }
        for idx, (name, params) in enumerate(optimizer_configs.items()):
            opt_rng = np.random.default_rng(int(child_seeds[1 + idx]))
            self._optimizers[name] = get_optimizer(
                name=name,
                dimensions=dims,
                bounds=bounds,
                rng=opt_rng,
                params=params,
            )

        # Initialize population
        self._population_mgr.initialize(fitness_fn)

        # Initialize all optimizers with the starting population
        positions = self._population_mgr.get_positions()
        fitness = self._population_mgr.get_fitness_values()
        for opt in self._optimizers.values():
            opt.initialize(positions, fitness)

        # Seed elite memory
        self._elite_memory.update(self._population_mgr.population)

        # Clear history
        self._convergence_history.clear()
        self._diversity_history.clear()
        self._strategy_history.clear()
        self._mean_fitness_history.clear()
        self._population_snapshots.clear()

        start_time = time.perf_counter()
        prev_best = self._population_mgr.best.fitness

        # ─── Main optimization loop ─────────────────────────────────────
        for iteration in range(max_iter):
            positions = self._population_mgr.get_positions()
            fitness_vals = self._population_mgr.get_fitness_values()

            # 1. Compute diagnostics
            self._diversity.compute(positions)
            self._convergence.update(
                best_fitness=self._population_mgr.best.fitness,
                fitness_values=fitness_vals,
            )

            # 2. Build metrics for strategy selector
            metrics = StrategyMetrics(
                diversity_index=self._diversity.diversity_index,
                fitness_variance=self._convergence.fitness_variance,
                improvement_rate=self._convergence.improvement_rate,
                stagnation_count=self._convergence.stagnation_count,
                iteration=iteration,
                max_iterations=max_iter,
                progress_ratio=iteration / max_iter,
            )

            # 3. Select optimizer
            previous_strategy = self._selector.current
            chosen_name = self._selector.select(metrics)
            optimizer = self._optimizers[chosen_name]

            # Notify optimizer if it just got switched in
            if chosen_name != previous_strategy:
                optimizer.on_switch_in(positions, fitness_vals, iteration)

            # 4. Generate new candidate positions
            new_positions = optimizer.step(
                positions=positions,
                fitness=fitness_vals,
                iteration=iteration,
                max_iterations=max_iter,
            )

            # 5. Evaluate and update population
            new_solutions = self._population_mgr.evaluate(
                positions=new_positions,
                fitness_fn=fitness_fn,
                source=chosen_name,
                generation=iteration,
            )
            self._population_mgr.update_population(
                new_solutions, selection="greedy"
            )

            # 6. Update elite memory
            self._elite_memory.update(self._population_mgr.population)

            # 7. Elite injection on stagnation
            if self._convergence.stagnation_count > 0 and \
               self._convergence.stagnation_count % (self.config.strategy.stagnation_limit * 2) == 0:
                self._elite_memory.inject_into_population(
                    self._population_mgr.population,
                    ratio=cfg.elite_memory.injection_ratio,
                )

            # 8. Record performance for selector
            curr_best = self._population_mgr.best.fitness
            improvement = prev_best - curr_best
            self._selector.record_performance(chosen_name, improvement)
            prev_best = curr_best

            # 9. Record history
            self._convergence_history.append(curr_best)
            self._diversity_history.append(self._diversity.diversity_index)
            self._strategy_history.append(chosen_name)
            self._mean_fitness_history.append(self._population_mgr.mean_fitness)

            # Snapshot population every 10 iterations (for animation)
            if iteration % 10 == 0:
                self._population_snapshots.append(positions.copy())

            # 10. Callback
            if callback is not None:
                info = {
                    "iteration": iteration,
                    "best_fitness": curr_best,
                    "mean_fitness": self._population_mgr.mean_fitness,
                    "diversity": self._diversity.diversity_index,
                    "strategy": chosen_name,
                    "stagnation": self._convergence.stagnation_count,
                    "improvement": improvement,
                }
                callback(iteration, info)

            # 11. Early stopping if converged
            if self._convergence.is_converged(tolerance=1e-15):
                logger.info(
                    "Converged at iteration %d (fitness variance < 1e-15)",
                    iteration,
                )
                break

            # Periodic logging
            if iteration % 50 == 0:
                logger.info(
                    "Iter %4d | best=%.6e | mean=%.6e | div=%.3f | "
                    "stag=%d | strategy=%s",
                    iteration,
                    curr_best,
                    self._population_mgr.mean_fitness,
                    self._diversity.diversity_index,
                    self._convergence.stagnation_count,
                    chosen_name,
                )

        elapsed = time.perf_counter() - start_time

        # ─── Compile results ────────────────────────────────────────────
        best = self._elite_memory.best or self._population_mgr.best
        results = {
            "best_fitness": best.fitness,
            "best_position": best.position.copy(),
            "convergence_history": self._convergence_history.copy(),
            "mean_fitness_history": self._mean_fitness_history.copy(),
            "diversity_history": self._diversity_history.copy(),
            "strategy_history": self._strategy_history.copy(),
            "strategy_usage": self._selector.usage_counts,
            "strategy_ratios": self._selector.usage_ratios,
            "total_evaluations": self._population_mgr.eval_count,
            "elapsed_seconds": elapsed,
            "final_iteration": len(self._convergence_history),
            "population_snapshots": self._population_snapshots,
            "elite_memory": self._elite_memory.get_elites(),
            "variance_history": self._convergence.variance_history,
        }

        logger.info(
            "Optimization complete: best=%.6e | evals=%d | time=%.2fs | "
            "strategy usage: %s",
            best.fitness,
            self._population_mgr.eval_count,
            elapsed,
            self._selector.usage_ratios,
        )

        return results

    def reset(self) -> None:
        """Reset all components for a new run."""
        if self._diversity:
            self._diversity.reset()
        if self._convergence:
            self._convergence.reset()
        if self._selector:
            self._selector.reset()
        self._convergence_history.clear()
        self._diversity_history.clear()
        self._strategy_history.clear()
        self._mean_fitness_history.clear()
        self._population_snapshots.clear()
