"""
Configuration management for ApexOpt.

Design Decision: Using Pydantic v2 for configuration validation provides:
1. Type safety at load time — catches invalid config values before optimization.
2. Default values — users only need to specify overrides.
3. Nested models — keeps optimizer-specific params cleanly scoped.

The load_config function supports merging a base default config with user
overrides, so experiment configs only need to specify what changes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ─── Nested config models ───────────────────────────────────────────────────


class ExperimentConfig(BaseModel):
    """Top-level experiment settings."""
    name: str = "default_experiment"
    seed: int = 42
    num_runs: int = 30
    output_dir: str = "output"


class PopulationConfig(BaseModel):
    """Population parameters."""
    size: int = 50
    dimensions: int = 30


class OptimizationConfig(BaseModel):
    """Global optimization parameters."""
    max_iterations: int = 500


class StrategyConfig(BaseModel):
    """Adaptive strategy selector thresholds."""
    diversity_high_threshold: float = 0.6
    diversity_low_threshold: float = 0.3
    improvement_threshold: float = 0.01
    stagnation_limit: int = 10
    min_iterations_before_switch: int = 5
    final_refinement_ratio: float = 0.8


class DEConfig(BaseModel):
    """Differential Evolution parameters."""
    F: float = 0.8
    CR: float = 0.9
    strategy: str = "rand1bin"


class ACOConfig(BaseModel):
    """Ant Colony Optimization (continuous) parameters."""
    archive_size: int = 50
    q: float = 0.5
    xi: float = 0.85


class GWOConfig(BaseModel):
    """Grey Wolf Optimizer parameters."""
    a_start: float = 2.0
    a_end: float = 0.0


class SAConfig(BaseModel):
    """Simulated Annealing parameters."""
    T_init: float = 1000.0
    T_min: float = 1e-8
    alpha: float = 0.99


class OptimizersConfig(BaseModel):
    """Container for all optimizer-specific configs."""
    de: DEConfig = Field(default_factory=DEConfig)
    aco: ACOConfig = Field(default_factory=ACOConfig)
    gwo: GWOConfig = Field(default_factory=GWOConfig)
    sa: SAConfig = Field(default_factory=SAConfig)


class EliteMemoryConfig(BaseModel):
    """Elite memory archive settings."""
    capacity: int = 20
    injection_ratio: float = 0.1


class VisualizationConfig(BaseModel):
    """Visualization settings."""
    enabled: bool = True
    live: bool = False
    dpi: int = 300
    format: str = "png"


class ReportingConfig(BaseModel):
    """Reporting and output settings."""
    csv_logging: bool = True
    generate_report: bool = True
    statistical_tests: bool = True


# ─── Root config ─────────────────────────────────────────────────────────────


class ApexOptConfig(BaseModel):
    """Root configuration for an ApexOpt experiment."""
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    optimizers: OptimizersConfig = Field(default_factory=OptimizersConfig)
    elite_memory: EliteMemoryConfig = Field(default_factory=EliteMemoryConfig)
    benchmarks: list[str] = Field(
        default_factory=lambda: [
            "sphere", "rastrigin", "ackley",
            "rosenbrock", "griewank", "schwefel",
        ]
    )
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


# ─── Loading ─────────────────────────────────────────────────────────────────


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base dict (override wins)."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ApexOptConfig:
    """Load and validate an ApexOpt configuration.

    Args:
        config_path: Path to a YAML config file. None uses all defaults.
        overrides: Dict of overrides to merge on top of file config.

    Returns:
        Validated ApexOptConfig instance.
    """
    raw: dict[str, Any] = {}

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        logger.info("Loaded config from %s", path)

    if overrides:
        raw = _deep_merge(raw, overrides)

    config = ApexOptConfig.model_validate(raw)
    return config
