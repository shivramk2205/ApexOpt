"""Benchmark functions and manager for ApexOpt."""

from apexopt.benchmarks.base import BaseBenchmark
from apexopt.benchmarks.registry import register_benchmark, get_benchmark, BENCHMARK_REGISTRY
from apexopt.benchmarks.manager import BenchmarkManager

# Import built-in benchmarks to trigger registration
import apexopt.benchmarks.functions  # noqa: F401

__all__ = [
    "BaseBenchmark",
    "register_benchmark",
    "get_benchmark",
    "BENCHMARK_REGISTRY",
    "BenchmarkManager",
]
