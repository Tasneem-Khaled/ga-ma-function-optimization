import matplotlib.pyplot as plt
import numpy as np


def plot_convergence(results, function_name):
    selected = [
        result for result in results
        if result["function"] == function_name
    ]

    ga_runs = [
        result for result in selected
        if result["algorithm"] == "GA"
    ]

    ma_runs = [
        result for result in selected
        if result["algorithm"] == "MA"
    ]

    if not ga_runs or not ma_runs:
        raise ValueError(f"Missing results for {function_name}")

    all_runs = ga_runs + ma_runs

    start = max(
        run["evaluations_over_gens"][0]
        for run in all_runs
    )  #max point of the experiments

    end = min(
        run["evaluations_over_gens"][-1]
        for run in all_runs
    )  #min point of the experiments

<<<<<<< Updated upstream
    evaluation_points = np.linspace(start, end, 200)

=======
    evaluation_points = np.unique([v for r in all_runs for v in r["evaluations_over_gens"] if start <= v <= end])
>>>>>>> Stashed changes
    plt.figure(figsize=(10, 6))

    for algorithm, runs in [("GA", ga_runs), ("MA", ma_runs)]:
        all_curves = []

        for run in runs:
<<<<<<< Updated upstream
            curve = np.interp(
                evaluation_points,
                run["evaluations_over_gens"],
                run["best_over_gens"]
            )
            all_curves.append(curve)
=======
            evaluations = np.asarray(run["evaluations_over_gens"])
            fitness = np.asarray(run["best_over_gens"])
            if len(evaluations) != len(fitness) or np.any(np.diff(evaluations) < 0):
                raise ValueError(f"Invalid convergence history for {algorithm} - {function_name}")
            indices = np.searchsorted(evaluations, evaluation_points, side="right") - 1
            curves.append(fitness[np.clip(indices, 0, len(fitness) - 1)])
>>>>>>> Stashed changes

        mean_fitness = np.mean(all_curves, axis=0)

<<<<<<< Updated upstream
        plt.plot(
            evaluation_points,
            mean_fitness,
            label=algorithm
        )
=======
        plt.step(evaluation_points, median_fitness, where="post", label=f"{algorithm} Median")
        plt.fill_between(evaluation_points, lower_bound, upper_bound, step="post", alpha=0.2, label=f"{algorithm} IQR")
>>>>>>> Stashed changes

    plt.xlabel("Function Evaluations")
    plt.ylabel("Best Fitness")
    plt.title(f"GA vs MA - Mean Convergence ({function_name})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_fitness_comparison(results):
    functions = list(dict.fromkeys(
        result["function"] for result in results
    ))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))  # 2 rows, 3 columns
    axes = axes.flatten()

    for i, function in enumerate(functions):
        ax = axes[i]

        ga_values = [
            result["best_fitness"]
            for result in results
            if result["function"] == function
            and result["algorithm"] == "GA"
        ]

        ma_values = [
            result["best_fitness"]
            for result in results
            if result["function"] == function
            and result["algorithm"] == "MA"
        ]

        if not ga_values or not ma_values:
            raise ValueError(f"Missing results for {function}")

        if any(value <= 0 for value in ga_values + ma_values):
            raise ValueError("Log scale requires positive fitness values")

        ax.boxplot(
            [ga_values, ma_values],
            tick_labels=["GA", "MA"],
            widths=0.5,
            showfliers=True
        )

        ax.set_yscale("log")
        ax.set_title(function.capitalize())
        ax.set_ylabel("Best Fitness (Log Scale)")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "GA vs MA - Fitness Distribution Across 10 Seeds",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()
