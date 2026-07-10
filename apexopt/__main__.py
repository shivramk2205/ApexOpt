"""
CLI entry point for ApexOpt.

Usage:
    apexopt                           # Run with default config
    apexopt --config custom.yaml      # Run with custom config
    apexopt --benchmarks sphere ackley  # Run specific benchmarks
    apexopt --runs 10 --iterations 200  # Override params
    python -m apexopt                 # Module execution
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from apexopt.config import load_config
from apexopt.engine import OptimizationEngine
from apexopt.benchmarks.manager import BenchmarkManager, RunResult
from apexopt.benchmarks.registry import get_benchmark, list_benchmarks
from apexopt.visualization.engine import VisualizationEngine
from apexopt.reporting.reporter import Reporter
from apexopt.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="apexopt",
        description="ApexOpt: Adaptive Hybrid Evolutionary Optimization Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  apexopt                              Run with defaults
  apexopt --config my_config.yaml      Custom configuration
  apexopt --benchmarks sphere ackley   Specific benchmarks
  apexopt --runs 5 --iterations 100    Quick test run
  apexopt --list-benchmarks            Show available benchmarks
        """,
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--benchmarks", "-b",
        nargs="+",
        default=None,
        help="Benchmark functions to evaluate.",
    )
    parser.add_argument(
        "--runs", "-r",
        type=int,
        default=None,
        help="Number of independent runs per benchmark.",
    )
    parser.add_argument(
        "--iterations", "-i",
        type=int,
        default=None,
        help="Maximum iterations per run.",
    )
    parser.add_argument(
        "--pop-size", "-p",
        type=int,
        default=None,
        help="Population size.",
    )
    parser.add_argument(
        "--dimensions", "-d",
        type=int,
        default=None,
        help="Search space dimensionality.",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=None,
        help="Base random seed.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory.",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable visualization generation.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Disable report generation.",
    )
    parser.add_argument(
        "--list-benchmarks",
        action="store_true",
        help="List available benchmarks and exit.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging.",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point for the CLI."""
    args = parse_args()

    # Handle --list-benchmarks
    if args.list_benchmarks:
        # Ensure benchmarks are loaded
        import apexopt.benchmarks  # noqa: F401
        print("Available benchmarks:")
        for name in list_benchmarks():
            bm = get_benchmark(name)
            print(f"  {name:<15} bounds={bm.default_bounds}, optimum={bm.global_optimum_value}")
        sys.exit(0)

    # Build config overrides from CLI args
    overrides: dict = {}
    if args.runs is not None:
        overrides.setdefault("experiment", {})["num_runs"] = args.runs
    if args.iterations is not None:
        overrides.setdefault("optimization", {})["max_iterations"] = args.iterations
    if args.pop_size is not None:
        overrides.setdefault("population", {})["size"] = args.pop_size
    if args.dimensions is not None:
        overrides.setdefault("population", {})["dimensions"] = args.dimensions
    if args.seed is not None:
        overrides.setdefault("experiment", {})["seed"] = args.seed
    if args.output is not None:
        overrides.setdefault("experiment", {})["output_dir"] = args.output
    if args.benchmarks is not None:
        overrides["benchmarks"] = args.benchmarks
    if args.no_viz:
        overrides.setdefault("visualization", {})["enabled"] = False

    # Load config
    config = load_config(config_path=args.config, overrides=overrides)

    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(
        level=log_level,
        log_dir=Path(config.experiment.output_dir) / "logs",
    )

    root_logger = logging.getLogger("apexopt")
    root_logger.info("=" * 60)
    root_logger.info("  ApexOpt: Adaptive Hybrid Evolutionary Optimization")
    root_logger.info("=" * 60)

    # Initialize components
    benchmark_mgr = BenchmarkManager(config.benchmarks)
    output_dir = Path(config.experiment.output_dir)

    viz_engine = None
    if config.visualization.enabled and not args.no_viz:
        viz_engine = VisualizationEngine(
            output_dir=output_dir / "plots",
            dpi=config.visualization.dpi,
            fmt=config.visualization.format,
        )

    reporter = Reporter(output_dir=output_dir)

    total_start = time.perf_counter()

    # ─── Run experiments ─────────────────────────────────────────────
    all_convergence_histories: dict[str, list[list[float]]] = {}
    all_best_fitness: dict[str, list[float]] = {}

    for bench_name in config.benchmarks:
        benchmark = benchmark_mgr.get_benchmark(bench_name)
        dims = config.population.dimensions
        bounds = benchmark.get_bounds(dims)

        root_logger.info("")
        root_logger.info("─" * 50)
        root_logger.info("Benchmark: %s (%d dimensions)", bench_name, dims)
        root_logger.info("─" * 50)

        runs: list[RunResult] = []
        convergence_histories: list[list[float]] = []

        for run_idx in range(config.experiment.num_runs):
            run_seed = config.experiment.seed + run_idx

            root_logger.info(
                "  Run %d/%d (seed=%d)",
                run_idx + 1, config.experiment.num_runs, run_seed,
            )

            engine = OptimizationEngine(config=config, seed=run_seed)
            results = engine.optimize(fitness_fn=benchmark, bounds=bounds)

            run_result = RunResult(
                benchmark_name=bench_name,
                run_index=run_idx,
                best_fitness=results["best_fitness"],
                best_position=results["best_position"],
                convergence_history=results["convergence_history"],
                diversity_history=results["diversity_history"],
                strategy_history=results["strategy_history"],
                elapsed_seconds=results["elapsed_seconds"],
                total_evaluations=results["total_evaluations"],
                final_iteration=results["final_iteration"],
                metadata={
                    "strategy_usage": results["strategy_usage"],
                    "strategy_ratios": results["strategy_ratios"],
                },
            )
            runs.append(run_result)
            convergence_histories.append(results["convergence_history"])

            # CSV log for each run
            if config.reporting.csv_logging:
                reporter.write_csv_log(results, bench_name, run_idx)

            # Viz for first run only (to save time)
            if viz_engine is not None and run_idx == 0:
                viz_engine.generate_all(
                    results=results,
                    benchmark_name=bench_name,
                    fitness_fn=benchmark,
                    bounds=bounds,
                )

        # Aggregate results
        benchmark_mgr.store_results(bench_name, runs)
        all_convergence_histories[bench_name] = convergence_histories
        all_best_fitness[bench_name] = [r.best_fitness for r in runs]

    total_elapsed = time.perf_counter() - total_start

    # ─── Generate summary outputs ───────────────────────────────────
    all_results = benchmark_mgr.get_all_results()

    if config.reporting.generate_report:
        config_summary = {
            "population_size": config.population.size,
            "dimensions": config.population.dimensions,
            "max_iterations": config.optimization.max_iterations,
            "num_runs": config.experiment.num_runs,
            "seed": config.experiment.seed,
            "total_time": f"{total_elapsed:.1f}s",
        }
        reporter.write_summary_csv(all_results)
        reporter.write_performance_report(all_results, config_summary)

    if config.reporting.statistical_tests:
        reporter.statistical_comparison(all_results)

    if viz_engine is not None:
        # Comparison plots
        viz_engine.plot_comparison_boxplot(
            results=all_best_fitness,
            title="ApexOpt — Benchmark Comparison",
            filename="comparison_boxplot",
        )
        viz_engine.plot_combined_convergence(
            all_histories=all_convergence_histories,
            title="ApexOpt — Multi-Benchmark Convergence",
            filename="combined_convergence",
        )

    root_logger.info("")
    root_logger.info("=" * 60)
    root_logger.info("  Experiment complete! Total time: %.1fs", total_elapsed)
    root_logger.info("  Output directory: %s", output_dir.resolve())
    root_logger.info("=" * 60)


if __name__ == "__main__":
    main()
