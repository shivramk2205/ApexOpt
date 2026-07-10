"""Core data structures and analyzers for ApexOpt."""

from apexopt.core.solution import Solution
from apexopt.core.population import PopulationManager
from apexopt.core.elite_memory import EliteMemory
from apexopt.core.diversity import DiversityAnalyzer
from apexopt.core.convergence import ConvergenceAnalyzer

__all__ = [
    "Solution",
    "PopulationManager",
    "EliteMemory",
    "DiversityAnalyzer",
    "ConvergenceAnalyzer",
]
