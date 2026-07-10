"""
Optimizer plugin registry for ApexOpt.

Design Decision: Using a simple module-level dict as the registry (rather than
metaclass magic or entry_points) keeps the registration mechanism transparent
and easy to debug. The @register_optimizer decorator auto-registers an optimizer
class by its `name` attribute at import time.

Third-party plugins register by importing this module and calling
@register_optimizer on their BaseOptimizer subclass. The framework's __init__.py
imports built-in optimizers to trigger their registration.
"""

from __future__ import annotations

import logging
from typing import Any, Type

import numpy as np

from apexopt.optimizers.base import BaseOptimizer

logger = logging.getLogger(__name__)

# Global registry mapping optimizer names to their classes
OPTIMIZER_REGISTRY: dict[str, Type[BaseOptimizer]] = {}


def register_optimizer(cls: Type[BaseOptimizer]) -> Type[BaseOptimizer]:
    """Class decorator that registers an optimizer in the global registry.

    Usage::

        @register_optimizer
        class MyOptimizer(BaseOptimizer):
            name = "my_opt"
            ...

    Args:
        cls: The optimizer class to register.

    Returns:
        The unmodified class (allows stacking decorators).
    """
    if not hasattr(cls, "name") or not cls.name:
        raise ValueError(
            f"Optimizer class {cls.__name__} must define a 'name' attribute."
        )
    if cls.name in OPTIMIZER_REGISTRY:
        logger.warning(
            "Overwriting optimizer '%s' (%s -> %s)",
            cls.name,
            OPTIMIZER_REGISTRY[cls.name].__name__,
            cls.__name__,
        )
    OPTIMIZER_REGISTRY[cls.name] = cls
    logger.debug("Registered optimizer: '%s' -> %s", cls.name, cls.__name__)
    return cls


def get_optimizer(
    name: str,
    dimensions: int,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    params: dict[str, Any] | None = None,
) -> BaseOptimizer:
    """Instantiate a registered optimizer by name.

    Args:
        name: Registered name of the optimizer.
        dimensions: Search space dimensionality.
        bounds: (lower_bounds, upper_bounds) arrays.
        rng: NumPy random generator.
        params: Algorithm-specific parameters.

    Returns:
        Instantiated optimizer.

    Raises:
        KeyError: If the optimizer name is not found in the registry.
    """
    if name not in OPTIMIZER_REGISTRY:
        available = ", ".join(sorted(OPTIMIZER_REGISTRY.keys()))
        raise KeyError(
            f"Unknown optimizer '{name}'. Available: [{available}]"
        )
    cls = OPTIMIZER_REGISTRY[name]
    return cls(dimensions=dimensions, bounds=bounds, rng=rng, params=params)


def list_optimizers() -> list[str]:
    """Return names of all registered optimizers."""
    return sorted(OPTIMIZER_REGISTRY.keys())
