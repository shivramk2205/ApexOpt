"""Optimizer plugin system for ApexOpt."""

from apexopt.optimizers.base import BaseOptimizer
from apexopt.optimizers.registry import register_optimizer, get_optimizer, OPTIMIZER_REGISTRY

# Import built-in optimizers to trigger registration
import apexopt.optimizers.de  # noqa: F401
import apexopt.optimizers.aco  # noqa: F401
import apexopt.optimizers.gwo  # noqa: F401
import apexopt.optimizers.sa  # noqa: F401

__all__ = [
    "BaseOptimizer",
    "register_optimizer",
    "get_optimizer",
    "OPTIMIZER_REGISTRY",
]
