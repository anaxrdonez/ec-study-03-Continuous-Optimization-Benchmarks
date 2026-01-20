from __future__ import annotations

from dataclasses import dataclass # To define a simple structure for each benchmark
from typing import Callable, Tuple, Dict
import numpy as np


Array = np.ndarray

@dataclass(frozen=True) # Inmutable
class Benchmark:
    """
    Minimization benchmark function with box constraints.
    """
    name: str
    func: Callable[[Array], Array]  # vectorized: (n,d) -> (n,)
    bounds: Tuple[float,float]       # (lower, upper)
    optimum: float = 0.0

def _ensure_2d(X:Array) -> Array:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2:
        raise ValueError(f"Expected X with shape (n,d) or (d,), got {X.shape}")
    return X

def sphere(X:Array) -> Array:
    """
    Sphere function: f(x) = sum_i x_i^2. Gloval min at 0 with f=0.
    """
    X= _ensure_2d(X)
    return np.sum(X**2, axis = 1)

def rastrigin(X: Array) -> Array:
    """Rastrigin: f(x)=10d + sum(x_i^2 - 10 cos(2pi x_i)). Global min at 0 with f=0."""
    X = _ensure_2d(X)
    d = X.shape[1]
    return 10.0 * d + np.sum(X**2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


def ackley(X: Array) -> Array:
    """Ackley (standard): global min at 0 with f=0."""
    X = _ensure_2d(X)
    d = X.shape[1]
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    s1 = np.sum(X**2, axis=1)
    s2 = np.sum(np.cos(c * X), axis=1)
    term1 = -a * np.exp(-b * np.sqrt(s1 / d))
    term2 = -np.exp(s2 / d)
    return term1 + term2 + a + np.e


BENCHMARKS: Dict[str, Benchmark] = {
    # typical bounds
    "sphere": Benchmark("sphere", sphere, bounds=(-5.12, 5.12), optimum=0.0),
    "rastrigin": Benchmark("rastrigin", rastrigin, bounds=(-5.12, 5.12), optimum=0.0),
    "ackley": Benchmark("ackley", ackley, bounds=(-32.768, 32.768), optimum=0.0),
}