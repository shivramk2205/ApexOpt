"""
Benchmark function registry for ApexOpt.

Mirrors the optimizer registry pattern for consistency.
"""

from __future__ import annotations

import logging
from typing import Type

from apexopt.benchmarks.base import BaseBenchmark

logger = logging.getLogger(__name__)

BENCHMARK_REGISTRY: dict[str, Type[BaseBenchmark]] = {}


def register_benchmark(cls: Type[BaseBenchmark]) -> Type[BaseBenchmark]:
    """Class decorator that registers a benchmark function.

    Usage::

        @register_benchmark
        class Sphere(BaseBenchmark):
            name = "sphere"
            ...
    """
    if not hasattr(cls, "name") or not cls.name:
        raise ValueError(
            f"Benchmark class {cls.__name__} must define a 'name' attribute."
        )
    if cls.name in BENCHMARK_REGISTRY:
        logger.warning(
            "Overwriting benchmark '%s' (%s -> %s)",
            cls.name,
            BENCHMARK_REGISTRY[cls.name].__name__,
            cls.__name__,
        )
    BENCHMARK_REGISTRY[cls.name] = cls
    logger.debug("Registered benchmark: '%s' -> %s", cls.name, cls.__name__)
    return cls


def get_benchmark(name: str) -> BaseBenchmark:
    """Instantiate a registered benchmark by name.

    Args:
        name: Registered name of the benchmark.

    Returns:
        Instantiated benchmark.

    Raises:
        KeyError: If not found.
    """
    if name not in BENCHMARK_REGISTRY:
        available = ", ".join(sorted(BENCHMARK_REGISTRY.keys()))
        raise KeyError(
            f"Unknown benchmark '{name}'. Available: [{available}]"
        )
    return BENCHMARK_REGISTRY[name]()


def list_benchmarks() -> list[str]:
    """Return names of all registered benchmarks."""
    return sorted(BENCHMARK_REGISTRY.keys())
