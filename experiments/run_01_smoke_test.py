import numpy as np

from ec_study_03.benchmarks import BENCHMARKS
from ec_study_03.optimizers import random_search


def main() -> None:
    bm = BENCHMARKS["sphere"]  # cambia a "rastrigin" o "ackley" si quieres

    dim = 10
    n_iterations = 50
    population_size = 100
    seed = 42

    result = random_search(
        benchmark=bm.func,
        dim=dim,
        bounds=bm.bounds,
        n_iterations=n_iterations,
        population_size=population_size,
        seed=seed,
    )

    print(f"Benchmark: {bm.name}")
    print(f"Dim: {dim}")
    print(f"Iterations: {n_iterations}")
    print(f"Population size: {population_size}")
    print(f"Evaluations: {result.n_evals}")
    print(f"Best f: {result.best_f:.6e}")
    print(f"History length: {len(result.history_best_f)}")
    print(f"First/Last history: {result.history_best_f[0]:.6e} -> {result.history_best_f[-1]:.6e}")


if __name__ == "__main__":
    main()
