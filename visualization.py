import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

def plot_convergence(results, function_name):
    selected = [r for r in results if r["function"] == function_name]
    ga_runs = [r for r in selected if r["algorithm"] == "GA"]
    ma_runs = [r for r in selected if r["algorithm"] == "MA"]

    if not ga_runs or not ma_runs:
        raise ValueError(f"Missing results for {function_name}")

    all_runs = ga_runs + ma_runs
    start = max(r["evaluations_over_gens"][0] for r in all_runs)
    end = min(r["evaluations_over_gens"][-1] for r in all_runs)
    if start >= end:
        raise ValueError(f"No common evaluation range for {function_name}")

    evaluation_points = np.unique([v for r in all_runs for v in r["evaluations_over_gens"] if start <= v <= end])
    plt.figure(figsize=(10, 6))

    for algorithm, runs in [("GA", ga_runs), ("MA", ma_runs)]:
        curves = []
        for run in runs:
            evaluations = np.asarray(run["evaluations_over_gens"])
            fitness = np.asarray(run["best_over_gens"])
            if len(evaluations) != len(fitness) or np.any(np.diff(evaluations) < 0):
                raise ValueError(f"Invalid convergence history for {algorithm} - {function_name}")
            indices = np.searchsorted(evaluations, evaluation_points, side="right") - 1
            curves.append(fitness[np.clip(indices, 0, len(fitness) - 1)])

        curves = np.asarray(curves)
        median_fitness = np.median(curves, axis=0)
        lower_bound = np.percentile(curves, 25, axis=0)
        upper_bound = np.percentile(curves, 75, axis=0)

        plt.step(evaluation_points, median_fitness, where="post", label=f"{algorithm} Median")
        plt.fill_between(evaluation_points, lower_bound, upper_bound, step="post", alpha=0.2, label=f"{algorithm} IQR")

    plt.xlabel("Function Evaluations")
    plt.ylabel("Best Fitness")
    plt.title(f"GA vs MA - Convergence ({function_name})")
    plt.yscale("symlog", linthresh=1e-12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_fitness_comparison(results):
    functions = list(dict.fromkeys(r["function"] for r in results))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, function in enumerate(functions):
        ax = axes[i]
        ga_values = [r["best_fitness"] for r in results if r["function"] == function and r["algorithm"] == "GA"]
        ma_values = [r["best_fitness"] for r in results if r["function"] == function and r["algorithm"] == "MA"]

        if not ga_values or not ma_values:
            raise ValueError(f"Missing results for {function}")
        if any(not np.isfinite(v) or v < 0 for v in ga_values + ma_values):
            raise ValueError("Fitness values must be finite and non-negative")

        ax.boxplot([ga_values, ma_values], tick_labels=["GA", "MA"], widths=0.5, showfliers=True)
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.set_title(function.capitalize())
        ax.set_ylabel("Best Fitness (Symmetric Log Scale)")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("GA vs MA - Fitness Distribution Across 10 Seeds", fontsize=15)
    plt.tight_layout()
    plt.show()

def plot_algorithm_convergence(results, function_name):
    selected = [r for r in results if r["function"] == function_name]
    if not selected:
        raise ValueError(f"No results found for {function_name}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, algorithm in zip(axes, ["GA", "MA"]):
        runs = [r["best_over_gens"] for r in selected if r["algorithm"] == algorithm]
        if not runs:
            raise ValueError(f"Missing {algorithm} results for {function_name}")

        min_length = min(len(r) for r in runs)
        histories = np.array([r[:min_length] for r in runs])
        generations = np.arange(min_length)

        median_fitness = np.median(histories, axis=0)
        lower_bound = np.percentile(histories, 25, axis=0)
        upper_bound = np.percentile(histories, 75, axis=0)

        ax.plot(generations, median_fitness, label=f"{algorithm} Median", linewidth=2)
        ax.fill_between(generations, lower_bound, upper_bound, alpha=0.2, label="IQR (25%-75%)")
        ax.set_title(f"{algorithm} - {function_name.capitalize()}")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best Fitness")
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Separate GA and MA Performance - {function_name.capitalize()}", fontsize=14)
    plt.tight_layout()
    plt.show()

def summarize_results(results):
    summary = []
    functions = sorted(set(r["function"] for r in results))

    for function in functions:
        for algorithm in ["GA", "MA"]:
            values = [r["best_fitness"] for r in results if r["function"] == function and r["algorithm"] == algorithm]
            if values:
                summary.append({
                    "Function": function,
                    "Algorithm": algorithm,
                    "Mean": np.mean(values),
                    "Std": np.std(values, ddof=1),
                    "Best": np.min(values),
                    "Worst": np.max(values)
                })

    return pd.DataFrame(summary)

def plot_execution_time(results, function_name):
    selected = [r for r in results if r["function"] == function_name]
    if not selected:
        raise ValueError(f"No results found for {function_name}")

    times = []
    for algorithm in ["GA", "MA"]:
        values = [r["execution_time"] for r in selected if r["algorithm"] == algorithm]
        if not values:
            raise ValueError(f"Missing {algorithm} results for {function_name}")
        times.append(np.median(values))

    plt.figure(figsize=(7, 5))
    plt.bar(["GA", "MA"], times)
    plt.title(f"Execution Time Comparison - {function_name.capitalize()}")
    plt.xlabel("Algorithm")
    plt.ylabel("Median Execution Time (seconds)")
    plt.grid(axis="y", alpha=0.3)
    plt.show()

def plot_evaluations_comparison(results, function_name):
    selected = [r for r in results if r["function"] == function_name]
    if not selected:
        raise ValueError(f"No results found for {function_name}")

    evaluations = []
    for algorithm in ["GA", "MA"]:
        values = [r["evaluations"] for r in selected if r["algorithm"] == algorithm]
        if not values:
            raise ValueError(f"Missing {algorithm} results for {function_name}")
        evaluations.append(np.median(values))

    plt.figure(figsize=(7, 5))
    plt.bar(["GA", "MA"], evaluations)
    plt.title(f"Function Evaluations Comparison - {function_name.capitalize()}")
    plt.xlabel("Algorithm")
    plt.ylabel("Median Function Evaluations")
    plt.grid(axis="y", alpha=0.3)
    plt.show()

def export_results_csv(results, filename="results/results.csv"):
    if not results:
        raise ValueError("No results to export")
    results_df = pd.DataFrame(results)
    for column in ["best_over_gens", "evaluations_over_gens"]:
        results_df[column] = results_df[column].apply(json.dumps)
    results_df.to_csv(filename, index=False)
    print(f"Results exported successfully to {filename}")
    return results_df

def export_results_json(results, filename="results/results.json"):
    if not results:
        raise ValueError("No results to export")
    with open(filename, "w") as file:
        json.dump(results, file, indent=4)
    print(f"Results exported successfully to {filename}")