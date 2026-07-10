"""
ApexOpt: Adaptive Hybrid Evolutionary Optimization Framework

A production-quality framework that intelligently combines multiple
metaheuristic optimization algorithms (ACO, DE, GWO, SA) through
an adaptive strategy selector.
"""

__version__ = "1.0.0"
__author__ = "Shiv Ram"

from apexopt.engine import OptimizationEngine
from apexopt.config import load_config

__all__ = ["OptimizationEngine", "load_config", "__version__"]
