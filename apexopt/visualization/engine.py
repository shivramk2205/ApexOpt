"""
Visualization Engine for ApexOpt.

Generates publication-quality graphs for optimization analysis.
All plots use a consistent dark theme with carefully chosen colors
for each optimizer.

Design Decision: Matplotlib is used directly (not Seaborn or Plotly)
because:
1. Publication-quality output with full control over every element.
2. No additional dependencies.
3. Animation support via FuncAnimation for convergence videos.
4. Consistent rendering across platforms.

The engine accepts pre-computed history data and generates static plots.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches

logger = logging.getLogger(__name__)

# ─── Style constants ─────────────────────────────────────────────────────

OPTIMIZER_COLORS = {
    "de": "#FF6B6B",    # Coral red
    "aco": "#4ECDC4",   # Teal
    "gwo": "#45B7D1",   # Sky blue
    "sa": "#FFA07A",    # Light salmon
}

OPTIMIZER_LABELS = {
    "de": "Differential Evolution",
    "aco": "Ant Colony Optimization",
    "gwo": "Grey Wolf Optimizer",
    "sa": "Simulated Annealing",
}

DARK_BG = "#1a1a2e"
DARK_FACE = "#16213e"
GRID_COLOR = "#2a2a4a"
TEXT_COLOR = "#e0e0e0"
ACCENT = "#e94560"


def _setup_dark_style() -> None:
    """Apply a consistent dark theme to all plots."""
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor": DARK_FACE,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.3,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "legend.facecolor": DARK_FACE,
        "legend.edgecolor": GRID_COLOR,
        "legend.labelcolor": TEXT_COLOR,
        "font.family": "sans-serif",
        "font.size": 11,
        "figure.dpi": 150,
    })


class VisualizationEngine:
    """Generates publication-quality visualizations from optimization data.

    Args:
        output_dir: Directory to save generated plots.
        dpi: Resolution for saved images.
        fmt: Image format ('png', 'pdf', 'svg').
    """

    def __init__(
        self,
        output_dir: str | Path = "output/plots",
        dpi: int = 300,
        fmt: str = "png",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.fmt = fmt
        _setup_dark_style()

    def plot_convergence(
        self,
        convergence_history: list[float],
        mean_history: list[float] | None = None,
        title: str = "Convergence Curve",
        filename: str = "convergence",
    ) -> Path:
        """Plot best fitness vs iteration with optional mean fitness.

        Args:
            convergence_history: Best fitness at each iteration.
            mean_history: Mean fitness at each iteration (optional).
            title: Plot title.
            filename: Base filename (without extension).

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        iterations = range(len(convergence_history))
        ax.semilogy(
            iterations,
            convergence_history,
            color=ACCENT,
            linewidth=2,
            label="Best Fitness",
            zorder=3,
        )

        if mean_history is not None:
            ax.semilogy(
                iterations,
                mean_history,
                color="#7B68EE",
                linewidth=1,
                alpha=0.6,
                label="Mean Fitness",
                zorder=2,
            )

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("Fitness (log scale)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(framealpha=0.8)

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved convergence plot: %s", path)
        return path

    def plot_diversity(
        self,
        diversity_history: list[float],
        title: str = "Population Diversity",
        filename: str = "diversity",
    ) -> Path:
        """Plot normalized diversity index over iterations.

        Args:
            diversity_history: Diversity index at each iteration.
            title: Plot title.
            filename: Base filename.

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(
            range(len(diversity_history)),
            diversity_history,
            color="#4ECDC4",
            linewidth=2,
        )
        ax.fill_between(
            range(len(diversity_history)),
            diversity_history,
            alpha=0.15,
            color="#4ECDC4",
        )

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("Diversity Index", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylim(bottom=0)

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved diversity plot: %s", path)
        return path

    def plot_strategy_timeline(
        self,
        strategy_history: list[str],
        title: str = "Strategy Usage Timeline",
        filename: str = "strategy_timeline",
    ) -> Path:
        """Plot which optimizer was active at each iteration as colored bars.

        Args:
            strategy_history: Optimizer name at each iteration.
            title: Plot title.
            filename: Base filename.

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(14, 3))

        # Create colored segments
        n = len(strategy_history)
        for i, strategy in enumerate(strategy_history):
            color = OPTIMIZER_COLORS.get(strategy, "#888888")
            ax.barh(0, 1, left=i, color=color, edgecolor="none", height=0.8)

        ax.set_xlim(0, n)
        ax.set_yticks([])
        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        # Legend
        patches = [
            mpatches.Patch(
                color=OPTIMIZER_COLORS[k],
                label=OPTIMIZER_LABELS[k],
            )
            for k in OPTIMIZER_COLORS
        ]
        ax.legend(
            handles=patches,
            loc="upper center",
            ncol=4,
            bbox_to_anchor=(0.5, -0.3),
            framealpha=0.8,
        )

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved strategy timeline: %s", path)
        return path

    def plot_strategy_pie(
        self,
        usage_counts: dict[str, int],
        title: str = "Strategy Usage Distribution",
        filename: str = "strategy_pie",
    ) -> Path:
        """Pie chart showing overall proportion of each optimizer's usage.

        Args:
            usage_counts: Dict mapping optimizer name to iteration count.
            title: Plot title.
            filename: Base filename.

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(8, 8))

        labels = []
        sizes = []
        colors = []
        for name in ["de", "aco", "gwo", "sa"]:
            count = usage_counts.get(name, 0)
            if count > 0:
                labels.append(OPTIMIZER_LABELS[name])
                sizes.append(count)
                colors.append(OPTIMIZER_COLORS[name])

        if sizes:
            wedges, texts, autotexts = ax.pie(
                sizes,
                labels=labels,
                colors=colors,
                autopct="%1.1f%%",
                startangle=90,
                textprops={"color": TEXT_COLOR, "fontsize": 11},
            )
            for text in autotexts:
                text.set_fontweight("bold")

        ax.set_title(title, fontsize=14, fontweight="bold")

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved strategy pie chart: %s", path)
        return path

    def plot_fitness_landscape_heatmap(
        self,
        fitness_fn: Any,
        bounds: tuple[np.ndarray, np.ndarray],
        best_position: np.ndarray | None = None,
        title: str = "Fitness Landscape",
        filename: str = "landscape_heatmap",
        resolution: int = 200,
    ) -> Path:
        """2D heatmap of the fitness function (first two dimensions).

        Args:
            fitness_fn: Objective function.
            bounds: (lower, upper) bounds.
            best_position: Optional best position to mark with a star.
            title: Plot title.
            filename: Base filename.
            resolution: Grid resolution per dimension.

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        lb, ub = bounds[0][:2], bounds[1][:2]
        x = np.linspace(lb[0], ub[0], resolution)
        y = np.linspace(lb[1], ub[1], resolution)
        X, Y = np.meshgrid(x, y)

        # Evaluate fitness on grid (holding other dims at 0)
        dims = len(bounds[0])
        Z = np.zeros_like(X)
        for i in range(resolution):
            for j in range(resolution):
                pos = np.zeros(dims)
                pos[0] = X[i, j]
                pos[1] = Y[i, j]
                Z[i, j] = fitness_fn(pos)

        # Log scale for better visualization
        Z_log = np.log10(np.maximum(Z, 1e-15))

        im = ax.pcolormesh(
            X, Y, Z_log,
            cmap="inferno",
            shading="auto",
        )
        fig.colorbar(im, ax=ax, label="log₁₀(fitness)")

        if best_position is not None:
            ax.plot(
                best_position[0],
                best_position[1],
                marker="*",
                markersize=20,
                color="#00FF00",
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=5,
            )

        ax.set_xlabel("x₁", fontsize=12)
        ax.set_ylabel("x₂", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved landscape heatmap: %s", path)
        return path

    def plot_comparison_boxplot(
        self,
        results: dict[str, list[float]],
        title: str = "Benchmark Comparison",
        filename: str = "comparison_boxplot",
    ) -> Path:
        """Box plot comparing best fitness across benchmarks.

        Args:
            results: Dict mapping benchmark name to list of best fitness values.
            title: Plot title.
            filename: Base filename.

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(14, 7))

        names = list(results.keys())
        data = [results[name] for name in names]

        bp = ax.boxplot(
            data,
            tick_labels=names,
            patch_artist=True,
            notch=True,
            medianprops={"color": ACCENT, "linewidth": 2},
        )

        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#7B68EE", "#98D8C8"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel("Best Fitness (log scale)", fontsize=12)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.xticks(rotation=15)

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved comparison boxplot: %s", path)
        return path

    def plot_combined_convergence(
        self,
        all_histories: dict[str, list[list[float]]],
        title: str = "Multi-Benchmark Convergence",
        filename: str = "combined_convergence",
    ) -> Path:
        """Overlaid convergence curves for multiple benchmarks.

        Args:
            all_histories: Dict of benchmark_name → list of convergence histories.
            title: Plot title.
            filename: Base filename.

        Returns:
            Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(14, 8))

        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#7B68EE", "#98D8C8"]

        for idx, (name, histories) in enumerate(all_histories.items()):
            color = colors[idx % len(colors)]

            # Plot median convergence with min/max band
            max_len = max(len(h) for h in histories)
            padded = np.full((len(histories), max_len), np.nan)
            for i, h in enumerate(histories):
                padded[i, :len(h)] = h

            median = np.nanmedian(padded, axis=0)
            q25 = np.nanpercentile(padded, 25, axis=0)
            q75 = np.nanpercentile(padded, 75, axis=0)

            iters = range(max_len)
            ax.semilogy(iters, median, color=color, linewidth=2, label=name)
            ax.fill_between(
                iters, q25, q75, color=color, alpha=0.15
            )

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("Best Fitness (log scale)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(framealpha=0.8)

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved combined convergence: %s", path)
        return path

    def plot_comprehensive_dashboard(
        self,
        convergence_history: list[float],
        diversity_history: list[float],
        strategy_history: list[str],
        usage_counts: dict[str, int],
        variance_history: list[float] | None = None,
        title: str = "ApexOpt Dashboard",
        filename: str = "dashboard",
    ) -> Path:
        """All-in-one dashboard with convergence, diversity, strategy, and usage.

        Args:
            convergence_history: Best fitness at each iteration.
            diversity_history: Diversity at each iteration.
            strategy_history: Strategy at each iteration.
            usage_counts: Total usage per optimizer.
            variance_history: Fitness variance at each iteration.
            title: Dashboard title.
            filename: Base filename.

        Returns:
            Path to saved plot.
        """
        fig = plt.figure(figsize=(20, 14))
        fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)

        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

        # 1. Convergence (top-left)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.semilogy(convergence_history, color=ACCENT, linewidth=2)
        ax1.set_title("Convergence", fontsize=13, fontweight="bold")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Best Fitness")

        # 2. Diversity (top-right)
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(diversity_history, color="#4ECDC4", linewidth=2)
        ax2.fill_between(
            range(len(diversity_history)), diversity_history,
            alpha=0.15, color="#4ECDC4",
        )
        ax2.set_title("Population Diversity", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Diversity Index")

        # 3. Strategy Timeline (middle, full width)
        ax3 = fig.add_subplot(gs[1, :])
        n = len(strategy_history)
        for i, strategy in enumerate(strategy_history):
            color = OPTIMIZER_COLORS.get(strategy, "#888888")
            ax3.barh(0, 1, left=i, color=color, edgecolor="none", height=0.8)
        ax3.set_xlim(0, n)
        ax3.set_yticks([])
        ax3.set_title("Strategy Timeline", fontsize=13, fontweight="bold")
        ax3.set_xlabel("Iteration")
        patches = [
            mpatches.Patch(color=OPTIMIZER_COLORS[k], label=OPTIMIZER_LABELS[k])
            for k in OPTIMIZER_COLORS
        ]
        ax3.legend(handles=patches, loc="upper right", ncol=4, framealpha=0.8)

        # 4. Strategy Pie (bottom-left)
        ax4 = fig.add_subplot(gs[2, 0])
        labels, sizes, colors = [], [], []
        for name in ["de", "aco", "gwo", "sa"]:
            count = usage_counts.get(name, 0)
            if count > 0:
                labels.append(OPTIMIZER_LABELS[name])
                sizes.append(count)
                colors.append(OPTIMIZER_COLORS[name])
        if sizes:
            ax4.pie(
                sizes, labels=labels, colors=colors,
                autopct="%1.1f%%", startangle=90,
                textprops={"color": TEXT_COLOR, "fontsize": 10},
            )
        ax4.set_title("Strategy Distribution", fontsize=13, fontweight="bold")

        # 5. Fitness Variance (bottom-right)
        ax5 = fig.add_subplot(gs[2, 1])
        if variance_history:
            ax5.semilogy(variance_history, color="#FFA07A", linewidth=2)
            ax5.set_title("Fitness Variance", fontsize=13, fontweight="bold")
            ax5.set_xlabel("Iteration")
            ax5.set_ylabel("Variance (log scale)")
        else:
            ax5.text(
                0.5, 0.5, "No variance data",
                ha="center", va="center", fontsize=12,
                transform=ax5.transAxes,
            )

        path = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved dashboard: %s", path)
        return path

    def generate_all(
        self,
        results: dict[str, Any],
        benchmark_name: str = "benchmark",
        fitness_fn: Any = None,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[Path]:
        """Generate all standard plots for a single optimization run.

        Args:
            results: Results dict from OptimizationEngine.optimize().
            benchmark_name: Name of the benchmark for plot titles.
            fitness_fn: Objective function (for landscape heatmap).
            bounds: Search bounds (for landscape heatmap).

        Returns:
            List of paths to generated plots.
        """
        prefix = benchmark_name.lower()
        paths = []

        paths.append(self.plot_convergence(
            convergence_history=results["convergence_history"],
            mean_history=results.get("mean_fitness_history"),
            title=f"{benchmark_name} — Convergence",
            filename=f"{prefix}_convergence",
        ))

        paths.append(self.plot_diversity(
            diversity_history=results["diversity_history"],
            title=f"{benchmark_name} — Diversity",
            filename=f"{prefix}_diversity",
        ))

        paths.append(self.plot_strategy_timeline(
            strategy_history=results["strategy_history"],
            title=f"{benchmark_name} — Strategy Timeline",
            filename=f"{prefix}_strategy_timeline",
        ))

        paths.append(self.plot_strategy_pie(
            usage_counts=results["strategy_usage"],
            title=f"{benchmark_name} — Strategy Usage",
            filename=f"{prefix}_strategy_pie",
        ))

        paths.append(self.plot_comprehensive_dashboard(
            convergence_history=results["convergence_history"],
            diversity_history=results["diversity_history"],
            strategy_history=results["strategy_history"],
            usage_counts=results["strategy_usage"],
            variance_history=results.get("variance_history"),
            title=f"ApexOpt Dashboard — {benchmark_name}",
            filename=f"{prefix}_dashboard",
        ))

        if fitness_fn is not None and bounds is not None:
            paths.append(self.plot_fitness_landscape_heatmap(
                fitness_fn=fitness_fn,
                bounds=bounds,
                best_position=results.get("best_position"),
                title=f"{benchmark_name} — Fitness Landscape",
                filename=f"{prefix}_landscape",
            ))

        return paths
