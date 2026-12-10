from config import BOUNDS,DIMENSIONS,POP_SIZE,SEEDS
from config import TOURNAMENT_SIZE,CROSSOVER_RATE,MUTATION_RATE
from config import SIGMA_FRACTION,ELITE_FRACTION
from config import LS_FRACTION,LS_STEP_FRACTION,LS_ITERATIONS
from config import MAX_EVALUATIONS

import random
from population import initial_population,population
from engine import run_algorithm

from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.griewank import griewank
from benchmarks.schwefel import schwefel

from visualization import (
    plot_convergence,
    plot_fitness_comparison,
    plot_algorithm_convergence,
    summarize_results,
    plot_execution_time,
    plot_evaluations_comparison,
    export_results_csv,
    export_results_json
)

FUNCTIONS = {
    "sphere": sphere,
    "rosenbrock": rosenbrock,
    "rastrigin": rastrigin,
    "ackley": ackley,
    "griewank": griewank,
    "schwefel": schwefel,
}


def run_comparison(func_name,func,seed,ga_pop,ma_pop):
    low,high = BOUNDS[func_name]
    sigma = SIGMA_FRACTION*(high-low)
    step_size = LS_STEP_FRACTION*(high-low)
    generations = MAX_EVALUATIONS //len(ga_pop)
    results = []

    for algorithm,pop,use_local_search in [("GA",ga_pop,False),("MA",ma_pop,True)]:
        best_individual,best_fitness,best_over_gens,evaluations,evaluations_over_gens,execution_time = run_algorithm(
            pop,func,generations,
            ELITE_FRACTION,TOURNAMENT_SIZE,
            low,high,sigma,MUTATION_RATE,
            use_local_search=use_local_search,
            step_size=step_size,
            max_iterations=LS_ITERATIONS,
            max_evaluations=MAX_EVALUATIONS,
            crossover_rate=CROSSOVER_RATE,
            rng=random.Random(seed),
            local_search_rate=LS_FRACTION)

        results.append({
            "function":func_name,
            "seed":seed,
            "algorithm":algorithm,
            "best_individual":best_individual,
            "best_fitness":best_fitness,
            "best_over_gens":best_over_gens,
            "evaluations":evaluations,
            "evaluations_over_gens":evaluations_over_gens,
            "execution_time":execution_time})
    return results

def show_visualizations(results):
    plot_fitness_comparison(results)
    summary = summarize_results(results)
    print("\nStatistical Summary:")
    print(summary)
    #visualizations for each benchmark function
    for function_name in FUNCTIONS:
        plot_convergence(results, function_name)
        plot_algorithm_convergence(results, function_name)
        plot_execution_time(results, function_name)
        plot_evaluations_comparison(results, function_name)
    export_results_csv(results)
    export_results_json(results)

def main():
    results = []
    for func_name,func in FUNCTIONS.items():
        for seed in SEEDS:
            rng = random.Random(seed)
            pop = population(POP_SIZE,DIMENSIONS,BOUNDS[func_name],rng)
            ga_pop = [ind[:] for ind in pop]
            ma_pop = [ind[:] for ind in pop]
            comparison = run_comparison(func_name,func,seed,ga_pop,ma_pop)
            results.extend(comparison)
            for result in comparison:
                print(result["function"],result["seed"],result["algorithm"],result["best_fitness"],result["evaluations"])
    return results


if __name__ == "__main__":
    results = main()
    print("Total runs:",len(results))
    show_visualizations(results)