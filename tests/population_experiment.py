import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import json
import math
import random
import statistics

from config import (
    BOUNDS,
    DIMENSIONS,
    SEEDS,
    TOURNAMENT_SIZE,
    CROSSOVER_RATE,
    MUTATION_RATE,
    SIGMA_FRACTION,
    ELITE_FRACTION,
    LS_FRACTION,
    LS_STEP_FRACTION,
    LS_ITERATIONS,
    MAX_EVALUATIONS,
)

from population import population, hybrid_population
from engine import run_algorithm

from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.griewank import griewank
from benchmarks.schwefel import schwefel

FUNCTIONS = {
    "sphere": sphere,
    "rosenbrock": rosenbrock,
    "rastrigin": rastrigin,
    "ackley": ackley,
    "griewank": griewank,
    "schwefel": schwefel,
}

POP_SIZES = [20, 50, 100]
INIT_METHODS = ["random", "hybrid"]
ALGORITHMS = [("GA", False), ("MA", True)]

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
)


def build_initial_population(method, func_name, func, count, seed):
    
    rng = random.Random(seed)
    bounds = BOUNDS[func_name]

    if method == "random":
        pop = population(count, DIMENSIONS, bounds, rng)
        return pop, 0

    pop, pool_cost = hybrid_population(count, DIMENSIONS, bounds, rng, func)
    return pop, pool_cost


def best_at(best_over_gens, evaluations_over_gens, limit):
    
    value = best_over_gens[0]
    for best, spent in zip(best_over_gens, evaluations_over_gens):
        if spent <= limit:
            value = best
        else:
            break
    return value


def run_one(func_name, func, count, method, algorithm, use_local_search, seed,
            budget=MAX_EVALUATIONS):
   
    low, high = BOUNDS[func_name]
    sigma = SIGMA_FRACTION * (high - low)
    step_size = LS_STEP_FRACTION * (high - low)
    generations = budget // count

    start_pop, initial_evaluations = build_initial_population(
        method, func_name, func, count, seed
    )

   
    initial_best = min(func(ind) for ind in start_pop)

   
    ga_pop = [ind[:] for ind in start_pop]
    ma_pop = [ind[:] for ind in start_pop]
    pop = ma_pop if use_local_search else ga_pop

    (best_individual, best_fitness, best_over_gens, evaluations,
     evaluations_over_gens, execution_time) = run_algorithm(
        pop,
        func,
        generations,
        ELITE_FRACTION,
        TOURNAMENT_SIZE,
        low,
        high,
        sigma,
        MUTATION_RATE,
        use_local_search=use_local_search,
        step_size=step_size,
        max_iterations=LS_ITERATIONS,
        max_evaluations=budget,
        crossover_rate=CROSSOVER_RATE,
        rng=random.Random(seed),
        local_search_rate=LS_FRACTION,
        initial_evaluations=initial_evaluations,
    )

    return {
        "function": func_name,
        "pop_size": count,
        "init": method,
        "algorithm": algorithm,
        "seed": seed,
        "initial_best": initial_best,
        "best_objective": best_fitness,
        "best_at_1000": best_at(best_over_gens, evaluations_over_gens, 1000),
        "best_at_5000": best_at(best_over_gens, evaluations_over_gens, 5000),
        "evaluations": evaluations,
        "init_evaluations": initial_evaluations,
        "generations": len(best_over_gens) - 1,
        "runtime_s": round(execution_time, 4),
        "curve_evaluations": [int(v) for v in evaluations_over_gens],
        "curve_best": [round(float(v), 10) for v in best_over_gens],
    }


def log10_floor(value, floor=1e-12):
    return round(math.log10(max(value, floor)), 4)


def summarize(rows):
    
    groups = {}
    for row in rows:
        key = (row["function"], row["pop_size"], row["init"], row["algorithm"])
        groups.setdefault(key, []).append(row)

    summary = []
    for (func_name, count, method, algorithm), runs in groups.items():
        values = sorted(run["best_objective"] for run in runs)
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
        summary.append(
            {
                "function": func_name,
                "pop_size": count,
                "init": method,
                "algorithm": algorithm,
                "runs": len(values),
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values),
                "q1": q1,
                "q3": q3,
                "iqr": q3 - q1,
                "min": values[0],
                "max": values[-1],
                "log10_median": log10_floor(statistics.median(values)),
                "mean_evals": statistics.mean(run["evaluations"] for run in runs),
                "mean_generations": statistics.mean(run["generations"] for run in runs),
                "init_evaluations": runs[0]["init_evaluations"],
                "mean_initial_best": statistics.mean(run["initial_best"] for run in runs),
                "median_best_at_1000": statistics.median(run["best_at_1000"] for run in runs),
                "median_best_at_5000": statistics.median(run["best_at_5000"] for run in runs),
            }
        )

    summary.sort(key=lambda r: (
        list(FUNCTIONS).index(r["function"]), r["pop_size"], r["algorithm"], r["init"]
    ))
    return summary


def sign_test_p(wins, decisive):
   
    if decisive == 0:
        return 1.0
    k = min(wins, decisive - wins)
    tail = sum(math.comb(decisive, i) for i in range(k + 1)) / 2 ** decisive
    return round(min(1.0, 2 * tail), 4)


def paired_comparison(rows):
   
    by_seed = {}
    for row in rows:
        key = (row["function"], row["pop_size"], row["algorithm"], row["seed"])
        by_seed.setdefault(key, {})[row["init"]] = row["best_objective"]

    groups = {}
    for (func_name, count, algorithm, seed), values in by_seed.items():
        if "random" not in values or "hybrid" not in values:
            continue
        groups.setdefault((func_name, count, algorithm), []).append(
            (values["random"], values["hybrid"])
        )

    paired = []
    for (func_name, count, algorithm), pairs in groups.items():
        hybrid_wins = sum(1 for r, h in pairs if h < r)
        random_wins = sum(1 for r, h in pairs if r < h)
        ties = len(pairs) - hybrid_wins - random_wins
        ratios = [r / h for r, h in pairs if h > 0 and r > 0]
        decisive = hybrid_wins + random_wins
        p_value = sign_test_p(hybrid_wins, decisive)
        paired.append(
            {
                "function": func_name,
                "pop_size": count,
                "algorithm": algorithm,
                "hybrid_wins": hybrid_wins,
                "random_wins": random_wins,
                "ties": ties,
                "median_ratio_random_over_hybrid": statistics.median(ratios) if ratios else None,
                "sign_test_p": p_value,
            }
        )

    paired.sort(key=lambda r: (
        list(FUNCTIONS).index(r["function"]), r["pop_size"], r["algorithm"]
    ))
    return paired


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in fieldnames})


def print_summary(summary):
    print()
    print("=" * 100)
    print("FINAL BEST OBJECTIVE after the full budget (mean +- std | median [IQR] over seeds)")
    print("=" * 100)
    print("{:10s} {:>4s} {:>6s} {:>3s}  {:>24s}  {:>26s} {:>10s}".format(
        "function", "N", "init", "alg", "mean +- std", "median [IQR]", "mean evals"))
    print("-" * 100)
    for row in summary:
        print("{:10s} {:>4d} {:>6s} {:>3s}  {:>24s}  {:>26s} {:>10.0f}".format(
            row["function"], row["pop_size"], row["init"], row["algorithm"],
            "{:.4e} +- {:.2e}".format(row["mean"], row["std"]),
            "{:.4e} [{:.2e}]".format(row["median"], row["iqr"]),
            row["mean_evals"]))


def print_paired(paired):
    print()
    print("=" * 100)
    print("PAIRED BY SEED: Hybrid vs Random (10 seeds per cell)")
    print("=" * 100)
    print("{:10s} {:>4s} {:>3s} {:>9s} {:>9s} {:>6s} {:>22s} {:>6s}".format(
        "function", "N", "alg", "hyb win", "rand win", "ties",
        "median ratio rnd/hyb", "p"))
    print("-" * 100)
    for row in paired:
        ratio = row["median_ratio_random_over_hybrid"]
        print("{:10s} {:>4d} {:>3s} {:>9d} {:>9d} {:>6d} {:>22s} {:>6.3f}".format(
            row["function"], row["pop_size"], row["algorithm"],
            row["hybrid_wins"], row["random_wins"], row["ties"],
            "n/a" if ratio is None else "{:.2f}x".format(ratio),
            row["sign_test_p"]))


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    total = len(FUNCTIONS) * len(POP_SIZES) * len(INIT_METHODS) * len(ALGORITHMS) * len(SEEDS)
    done = 0

    for func_name, func in FUNCTIONS.items():
        for count in POP_SIZES:
            for method in INIT_METHODS:
                for algorithm, use_local_search in ALGORITHMS:
                    for seed in SEEDS:
                        rows.append(run_one(func_name, func, count, method,
                                            algorithm, use_local_search, seed))
                        done += 1
                    print("[{:3d}/{}] {:10s} N={:<4d} {:6s} {}".format(
                        done, total, func_name, count, method, algorithm))

    summary = summarize(rows)
    paired = paired_comparison(rows)

    write_csv(
        os.path.join(RESULTS_DIR, "population_experiments.csv"),
        rows,
        ["function", "pop_size", "init", "algorithm", "seed", "initial_best",
         "best_at_1000", "best_at_5000", "best_objective", "evaluations",
         "init_evaluations", "generations", "runtime_s"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "population_summary.csv"),
        summary,
        ["function", "pop_size", "init", "algorithm", "runs", "mean", "std", "median",
         "q1", "q3", "iqr", "min", "max", "log10_median", "mean_evals",
         "mean_generations", "init_evaluations", "mean_initial_best",
         "median_best_at_1000", "median_best_at_5000"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "population_paired.csv"),
        paired,
        ["function", "pop_size", "algorithm", "hybrid_wins", "random_wins", "ties",
         "median_ratio_random_over_hybrid", "sign_test_p"],
    )
    with open(os.path.join(RESULTS_DIR, "population_experiments.json"), "w") as handle:
        json.dump({"runs": rows, "summary": summary, "paired": paired}, handle, indent=2)

    print_summary(summary)
    print_paired(paired)

    print()
    print("Total runs:", len(rows))
    print("Files written to:", RESULTS_DIR)
    return rows, summary, paired


if __name__ == "__main__":
    main()
