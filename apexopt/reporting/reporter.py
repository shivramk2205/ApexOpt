"""
Reporting module for ApexOpt.

Generates CSV experiment logs, performance reports, and statistical
comparisons using Wilcoxon signed-rank tests for rigorous comparison.

Design Decision: We use non-parametric Wilcoxon signed-rank tests rather
than t-tests because metaheuristic fitness distributions are typically
non-Gaussian (heavy tails, multimodal). The Wilcoxon test makes no
distributional assumptions and is the standard in EC research papers.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from apexopt.benchmarks.manager import BenchmarkResults

logger = logging.getLogger(__name__)


class Reporter:
    """Generates experiment reports, CSV logs, and statistical comparisons.

    Args:
        output_dir: Directory for all report outputs.
    """

    def __init__(self, output_dir: str | Path = "output") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_csv_log(
        self,
        results: dict[str, Any],
        benchmark_name: str,
        run_index: int,
        filename: str | None = None,
    ) -> Path:
        """Write a detailed iteration-by-iteration CSV log.

        Args:
            results: Results dict from OptimizationEngine.optimize().
            benchmark_name: Name of the benchmark.
            run_index: Run number.
            filename: Custom filename (auto-generated if None).

        Returns:
            Path to the CSV file.
        """
        if filename is None:
            filename = f"{benchmark_name}_run{run_index:03d}.csv"

        csv_path = self.output_dir / "logs" / filename
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "iteration",
                "best_fitness",
                "mean_fitness",
                "diversity_index",
                "strategy",
            ])

            conv = results.get("convergence_history", [])
            mean = results.get("mean_fitness_history", [])
            div = results.get("diversity_history", [])
            strat = results.get("strategy_history", [])

            for i in range(len(conv)):
                writer.writerow([
                    i,
                    conv[i] if i < len(conv) else "",
                    mean[i] if i < len(mean) else "",
                    div[i] if i < len(div) else "",
                    strat[i] if i < len(strat) else "",
                ])

        logger.info("CSV log saved: %s", csv_path)
        return csv_path

    def write_summary_csv(
        self,
        all_results: dict[str, BenchmarkResults],
        filename: str = "summary.csv",
    ) -> Path:
        """Write a summary CSV with aggregated statistics per benchmark.

        Args:
            all_results: Dict of benchmark_name → BenchmarkResults.
            filename: Output filename.

        Returns:
            Path to the summary CSV.
        """
        csv_path = self.output_dir / filename
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "benchmark",
                "num_runs",
                "mean_best",
                "std_best",
                "median_best",
                "min_best",
                "max_best",
                "mean_time_s",
                "mean_evaluations",
            ])

            for name, br in sorted(all_results.items()):
                writer.writerow([
                    name,
                    len(br.runs),
                    f"{br.mean_best:.6e}",
                    f"{br.std_best:.6e}",
                    f"{br.median_best:.6e}",
                    f"{br.min_best:.6e}",
                    f"{br.max_best:.6e}",
                    f"{br.mean_time:.3f}",
                    f"{br.mean_evaluations:.0f}",
                ])

        logger.info("Summary CSV saved: %s", csv_path)
        return csv_path

    def write_performance_report(
        self,
        all_results: dict[str, BenchmarkResults],
        config_summary: dict[str, Any] | None = None,
        filename: str = "performance_report.txt",
    ) -> Path:
        """Generate a detailed human-readable performance report.

        Args:
            all_results: Dict of benchmark_name → BenchmarkResults.
            config_summary: Optional config dict to include in the report.
            filename: Output filename.

        Returns:
            Path to the report.
        """
        report_path = self.output_dir / filename

        lines = []
        lines.append("=" * 72)
        lines.append("  ApexOpt Performance Report")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 72)
        lines.append("")

        if config_summary:
            lines.append("Configuration:")
            for key, val in config_summary.items():
                lines.append(f"  {key}: {val}")
            lines.append("")

        lines.append("-" * 72)
        lines.append(f"{'Benchmark':<15} {'Mean±Std':<25} {'Median':<15} "
                      f"{'Best':<15} {'Time(s)':<10}")
        lines.append("-" * 72)

        for name in sorted(all_results.keys()):
            br = all_results[name]
            lines.append(
                f"{name:<15} "
                f"{br.mean_best:.4e}±{br.std_best:.2e}  "
                f"{br.median_best:<15.4e} "
                f"{br.min_best:<15.4e} "
                f"{br.mean_time:<10.3f}"
            )

        lines.append("-" * 72)
        lines.append("")

        # Strategy usage summary
        lines.append("Strategy Usage Summary (averaged across all runs):")
        lines.append("-" * 50)
        for name, br in sorted(all_results.items()):
            if br.runs:
                lines.append(f"\n  {name}:")
                # Aggregate strategy counts from metadata if available
                for run in br.runs[:1]:  # Show first run as example
                    if hasattr(run, 'metadata') and 'strategy_usage' in run.metadata:
                        usage = run.metadata['strategy_usage']
                        total = sum(usage.values())
                        for strat, count in sorted(usage.items()):
                            pct = count / total * 100 if total > 0 else 0
                            lines.append(f"    {strat}: {count} ({pct:.1f}%)")

        lines.append("")
        lines.append("=" * 72)
        lines.append("  End of Report")
        lines.append("=" * 72)

        report_path.write_text("\n".join(lines))
        logger.info("Performance report saved: %s", report_path)
        return report_path

    def statistical_comparison(
        self,
        all_results: dict[str, BenchmarkResults],
        filename: str = "statistical_comparison.txt",
    ) -> Path:
        """Perform pairwise Wilcoxon signed-rank tests between benchmarks.

        For ApexOpt, this compares performance across benchmarks to identify
        which functions the framework handles best.

        Args:
            all_results: Dict of benchmark_name → BenchmarkResults.
            filename: Output filename.

        Returns:
            Path to the statistical comparison report.
        """
        report_path = self.output_dir / filename

        lines = []
        lines.append("=" * 72)
        lines.append("  Statistical Comparison Report")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("  Method: Wilcoxon Signed-Rank Test (α=0.05)")
        lines.append("=" * 72)
        lines.append("")

        names = sorted(all_results.keys())

        # Descriptive statistics
        lines.append("Descriptive Statistics:")
        lines.append("-" * 72)
        lines.append(
            f"{'Benchmark':<15} {'n':<5} {'Mean':<15} {'Std':<15} "
            f"{'Min':<15} {'Max':<15}"
        )
        lines.append("-" * 72)
        for name in names:
            br = all_results[name]
            vals = br.best_fitness_values
            lines.append(
                f"{name:<15} {len(vals):<5} {np.mean(vals):<15.4e} "
                f"{np.std(vals):<15.4e} {np.min(vals):<15.4e} "
                f"{np.max(vals):<15.4e}"
            )
        lines.append("")

        # Pairwise comparisons
        if len(names) >= 2:
            lines.append("Pairwise Wilcoxon Tests:")
            lines.append("-" * 72)
            lines.append(
                f"{'A vs B':<30} {'p-value':<12} {'Significant?':<15} "
                f"{'Winner':<15}"
            )
            lines.append("-" * 72)

            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a = all_results[names[i]].best_fitness_values
                    b = all_results[names[j]].best_fitness_values

                    # Ensure equal length
                    min_len = min(len(a), len(b))
                    a_trunc = a[:min_len]
                    b_trunc = b[:min_len]

                    try:
                        stat, p_value = stats.wilcoxon(a_trunc, b_trunc)
                        significant = "YES" if p_value < 0.05 else "NO"
                        if significant == "YES":
                            winner = (
                                names[i]
                                if np.median(a_trunc) < np.median(b_trunc)
                                else names[j]
                            )
                        else:
                            winner = "tie"
                    except ValueError:
                        p_value = float("nan")
                        significant = "N/A"
                        winner = "N/A"

                    comparison = f"{names[i]} vs {names[j]}"
                    lines.append(
                        f"{comparison:<30} {p_value:<12.4e} "
                        f"{significant:<15} {winner:<15}"
                    )

        lines.append("")
        lines.append("=" * 72)

        report_path.write_text("\n".join(lines))
        logger.info("Statistical comparison saved: %s", report_path)
        return report_path
