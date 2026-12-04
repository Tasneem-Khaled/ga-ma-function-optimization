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
    )  # Maximum starting point across experiments

    end = min(
        run["evaluations_over_gens"][-1]
        for run in all_runs
    )  # Minimum ending point across experiments

    evaluation_points = np.linspace(start, end, 200)

    plt.figure(figsize=(10, 6))

    for algorithm, runs in [("GA", ga_runs), ("MA", ma_runs)]:
        all_curves = []

        for run in runs:
            curve = np.interp(
                evaluation_points,
                run["evaluations_over_gens"],
                run["best_over_gens"]
            )
            all_curves.append(curve)

        mean_fitness = np.mean(all_curves, axis=0)

        plt.plot(
            evaluation_points,
            mean_fitness,
            label=algorithm
        )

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
