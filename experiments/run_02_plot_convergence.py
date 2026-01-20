from pathlib import Path
import matplotlib.pyplot as plt

from ec_study_03.benchmarks import BENCHMARKS
from ec_study_03.optimizers import random_search


def main() -> None:
    bm = BENCHMARKS["sphere"]

    dim = 10
    n_iterations = 200
    population_size = 200
    seed = 42

    result = random_search(
        benchmark=bm.func,
        dim=dim,
        bounds=bm.bounds,
        n_iterations=n_iterations,
        population_size=population_size,
        seed=seed,
    )

    # Plot convergence (best-so-far)
    plt.figure()
    plt.plot(result.history_best_f)
    plt.xlabel("Iteration")
    plt.ylabel("Best-so-far objective value")
    plt.title(f"Convergence — {bm.name} (d={dim})")

    # Save figure
    out_dir = Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"convergence_{bm.name}_d{dim}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")

    # Show + print path
    plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
