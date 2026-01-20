from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

Array = np.ndarray[np.float64]

@dataclass
class OptimizationResult:
    """
    Standard output of an optimizaer run.
    """
    best_x: Array                 # shape (d,)
    best_f: float                 # best objective value found
    history_best_f: List[float]   # best-so-far value per iteration
    n_evals: int                  # total number of function evaluations
    seed: Optional[int] = None    # to reproduce runs

def random_search(
    benchmark,
    dim:int,
    bounds: tuple[float,float],
    n_iterations: int,
    population_size: int,
    seed: int | None = None 
    ) -> OptimizationResult:
    """
    Random Search optimizer for continuous benchmark functions.

    Parameters
    ----------
    benchmark
        Benchmark function to minimize. Must accept an array of shape (n, d)
        and return an array of fitness values of shape (n,).
    dim
        Dimensionality of the search space.
    bounds
        Tuple (lower, upper) defining box constraints for each dimension.
    n_iterations
        Number of optimization iterations.
    population_size
        Number of candidate solutions evaluated per iteration.
    seed
        Optional random seed for reproducibility.

    Returns
    -------
    OptimizationResult
        Object containing the best solution found, its fitness value,
        the convergence history, and evaluation statistics.
    """
    # ---- initialization ----
    rng = np.random.default_rng(seed)

    lower, upper = bounds

    best_f = float("inf")
    best_x = None
    
    history_best_f: list[float] = []
    n_evals = 0

    # --- optimization loop ---
    for _ in range(n_iterations):

        # 1) sample population uniformly within bounds
        X = rng.uniform(
            low=lower,
            high=upper,
            size=(population_size, dim),
        )

        # 2) evaluate benchmark on the population
        F = benchmark(X)
        n_evals += population_size

        # 3) find best candidate of this iteration
        idx = int(np.argmin(F))
        f_iter = float(F[idx])
        x_iter = X[idx]

        # 4) update global best if improved
        if f_iter < best_f:
            best_f = f_iter
            best_x = x_iter

        # 5) store best-so-far value (for convergence curve)
        history_best_f.append(best_f)

    # --- return results ---
    return OptimizationResult(
        best_x=best_x,
        best_f=best_f,
        history_best_f=history_best_f,
        n_evals=n_evals,
        seed=seed,
    )