from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from ec_study_03.benchmarks import BENCHMARKS
from ec_study_03.optimizers import random_search


def main() -> None:
    bm = BENCHMARKS["sphere"]
    dim = 10
    seed = 42

    # Fixed evaluation budget
    eval_budget = 50_000

    # Compare different population sizes under the same eval budget
    population_sizes = [20, 50, 100, 200, 500]

    out_fig_dir = Path("figures")
    out_res_dir = Path("results")
    out_fig_dir.mkdir(exist_ok=True)
    out_res_dir.mkdir(exist_ok=True)

    plt.figure()

    rows = []
    for pop in population_sizes:
        n_iterations = eval_budget // pop  # keep n_evals approx constant

        result = random_search(
            benchmark=bm.func,
            dim=dim,
            bounds=bm.bounds,
            n_iterations=n_iterations,
            population_size=pop,
            seed=seed,
        )

        # Plot
        plt.plot(result.history_best_f, label=f"pop={pop} (iters={n_iterations})")

        # Save summary row
        rows.append(
            {
                "benchmark": bm.name,
                "dim": dim,
                "seed": seed,
                "eval_budget": eval_budget,
                "population_size": pop,
                "n_iterations": n_iterations,
                "n_evals": result.n_evals,
                "best_f": result.best_f,
            }
        )

    plt.xlabel("Iteration")
    plt.ylabel("Best-so-far objective value")
    plt.title(f"Random Search — population size comparison ({bm.name}, d={dim})")
    plt.legend()

    fig_path = out_fig_dir / f"compare_population_{bm.name}_d{dim}.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved figure: {fig_path}")

    df = pd.DataFrame(rows)
    csv_path = out_res_dir / f"compare_population_{bm.name}_d{dim}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results: {csv_path}")
    print(df)


if __name__ == "__main__":
    main()
