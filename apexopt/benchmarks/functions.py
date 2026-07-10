"""
Standard benchmark functions for optimization algorithm evaluation.

All six benchmarks from the CEC competition standards, each with correct
bounds, known global optimum, and vectorized NumPy implementation.

Design Decision: These are the standard test suite used in metaheuristic
research papers. They span the taxonomy of optimization difficulty:
- Sphere: Unimodal, convex — tests raw convergence speed.
- Rosenbrock: Unimodal, non-convex — tests ability to follow a narrow valley.
- Rastrigin: Highly multimodal — tests global search ability.
- Ackley: Multimodal with a large basin — tests balance of local/global search.
- Griewank: Multimodal with product term — tests ability to escape local optima.
- Schwefel: Deceptive — global optimum is far from next-best local optimum.
"""

from __future__ import annotations

import numpy as np

from apexopt.benchmarks.base import BaseBenchmark
from apexopt.benchmarks.registry import register_benchmark


@register_benchmark
class Sphere(BaseBenchmark):
    """Sphere function: f(x) = sum(x_i^2).

    Unimodal, convex, separable. The simplest benchmark — any
    reasonable optimizer should solve this quickly. Useful as a
    sanity check and for measuring raw convergence speed.

    Global minimum: f(0, ..., 0) = 0
    Bounds: [-5.12, 5.12]^n
    """

    name = "sphere"
    default_bounds = (-5.12, 5.12)
    global_optimum_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        return float(np.sum(x ** 2))


@register_benchmark
class Rastrigin(BaseBenchmark):
    """Rastrigin function: f(x) = 10n + sum(x_i^2 - 10*cos(2*pi*x_i)).

    Highly multimodal with ~10^n local minima arranged in a regular lattice.
    The cosine term creates the local optima, making it a severe test of
    global optimization ability. The global structure is a paraboloid.

    Global minimum: f(0, ..., 0) = 0
    Bounds: [-5.12, 5.12]^n
    """

    name = "rastrigin"
    default_bounds = (-5.12, 5.12)
    global_optimum_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        return float(10.0 * n + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


@register_benchmark
class Ackley(BaseBenchmark):
    """Ackley function with exponential and cosine terms.

    Multimodal with a nearly flat outer region and a large hole at the center.
    Tests the optimizer's ability to find the global basin and then converge.
    The flat outer regions can trap algorithms that rely on gradient information.

    Global minimum: f(0, ..., 0) = 0
    Bounds: [-32.768, 32.768]^n
    """

    name = "ackley"
    default_bounds = (-32.768, 32.768)
    global_optimum_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        sum_sq = np.sum(x ** 2)
        sum_cos = np.sum(np.cos(2.0 * np.pi * x))
        return float(
            -20.0 * np.exp(-0.2 * np.sqrt(sum_sq / n))
            - np.exp(sum_cos / n)
            + 20.0
            + np.e
        )


@register_benchmark
class Rosenbrock(BaseBenchmark):
    """Rosenbrock function: sum of 100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2.

    Unimodal in 2D/3D but becomes multimodal in higher dimensions (n >= 4).
    The global optimum lies inside a long, narrow, parabolic-shaped flat
    valley. Finding the valley is trivial; converging to the minimum is hard.
    Tests an optimizer's patience and ability to navigate flat landscapes.

    Global minimum: f(1, ..., 1) = 0
    Bounds: [-5, 10]^n (some sources use [-2.048, 2.048])
    """

    name = "rosenbrock"
    default_bounds = (-5.0, 10.0)
    global_optimum_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        return float(
            np.sum(
                100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2
            )
        )

    def get_optimum_position(self, dimensions: int) -> np.ndarray:
        return np.ones(dimensions)


@register_benchmark
class Griewank(BaseBenchmark):
    """Griewank function: 1 + sum(x_i^2/4000) - prod(cos(x_i/sqrt(i+1))).

    Multimodal with a product of cosines creating interaction between
    dimensions. In high dimensions, the product term approaches zero,
    making the function behave more like a sphere. Tests scalability
    of the optimizer with dimensionality.

    Global minimum: f(0, ..., 0) = 0
    Bounds: [-600, 600]^n
    """

    name = "griewank"
    default_bounds = (-600.0, 600.0)
    global_optimum_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        sum_term = np.sum(x ** 2) / 4000.0
        indices = np.arange(1, n + 1, dtype=np.float64)
        prod_term = np.prod(np.cos(x / np.sqrt(indices)))
        return float(1.0 + sum_term - prod_term)


@register_benchmark
class Schwefel(BaseBenchmark):
    """Schwefel function: 418.9829*n - sum(x_i * sin(sqrt(|x_i|))).

    The most deceptive benchmark: the global optimum is geometrically
    distant from the next-best local optima. This punishes algorithms
    that converge prematurely to the nearest attractor. The second-best
    local minimum is far from the global optimum, testing true global
    search capability.

    Global minimum: f(420.9687, ..., 420.9687) ≈ 0
    Bounds: [-500, 500]^n
    """

    name = "schwefel"
    default_bounds = (-500.0, 500.0)
    global_optimum_value = 0.0

    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        return float(
            418.9829 * n - np.sum(x * np.sin(np.sqrt(np.abs(x))))
        )

    def get_optimum_position(self, dimensions: int) -> np.ndarray:
        return np.full(dimensions, 420.9687)
