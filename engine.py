import copy

import time
import random

from selection import tournament_selection,rank_selection
# from operators import crossover,mutate
# from tests.operators_experiments import mutate_uniform,mutate_boundary,crossover_two_point,crossover_arithmetic,crossover_uniform
from operators import mutate, crossover_arithmetic
from tests.operators_experiments import crossover, mutate_uniform, mutate_boundary, crossover_two_point, crossover_uniform
from local_search import local_search

def fitness(objective_func, population):
    return [objective_func(x) for x in population]

def elitism(population, scores, elitism_rate):
    graded = sorted([(scores[i], population[i]) for i in range(len(population))])
    elitism_individuals = int(len(population) * elitism_rate)
    return [individual[1].copy() for individual in graded[:elitism_individuals]] # best individuals mn el population

def evolve(population, scores, objective_func, elitism_rate, tournament_size, low, high, sigma, mutation_rate,crossover_rate, rng,
           #MA parameters
           use_local_search=False, step_size=None, max_iterations=3,crossover_method="single_point",mutation_method="gaussian"
           ,local_search_rate=1.0,local_search_func=local_search,selection_method="tournament"):
    elites = elitism(population, scores, elitism_rate)
    children_count = len(population) - len(elites)
    children = []
    evaluations = 0
    local_search_indices = []

    if use_local_search:
        local_search_count = int(children_count * local_search_rate)
        local_search_indices = rng.sample(range(children_count), local_search_count)

    while len(children) < children_count:
        fitness_fn = lambda x:scores[population.index(x)]
        if selection_method == "tournament":
            parents = tournament_selection(population,fitness_fn,2,tournament_size,rng)
        elif selection_method == "rank":
            parents = rank_selection(population,fitness_fn,2,rng)
        else:
            raise ValueError("Invalid selection method")
        parent1, parent2 = parents #packing and unpacking tuples ;)
        if crossover_method == "single_point":
            child1, child2 = crossover(parent1,parent2,crossover_rate,rng)
        elif crossover_method == "two_point":
            child1, child2 = crossover_two_point(parent1,parent2,crossover_rate,rng)
        elif crossover_method == "arithmetic":
            child1, child2 = crossover_arithmetic(parent1,parent2,crossover_rate,rng)
        elif crossover_method == "uniform":
            child1, child2 = crossover_uniform(parent1,parent2,crossover_rate,rng)
        else:
            raise ValueError("Invalid crossover method")
        # mutated_child1 = mutate(child1,low, high, sigma,mutation_rate,rng)
        # mutated_child2 = mutate(child2,low, high, sigma, mutation_rate,rng)
        if mutation_method == "gaussian":
            mutated_child1 = mutate(child1, low, high, sigma,mutation_rate,rng)
            mutated_child2 = mutate(child2, low, high, sigma,mutation_rate,rng)
        elif mutation_method == "uniform":
            mutated_child1 = mutate_uniform(child1,low, high,mutation_rate,rng)
            mutated_child2 = mutate_uniform(child2, low, high,mutation_rate,rng)
        elif mutation_method == "boundary":
            mutated_child1 = mutate_boundary(child1, low, high,mutation_rate,rng)
            mutated_child2 = mutate_boundary(child2,low, high,mutation_rate,rng)

        else:
            raise ValueError("Invalid mutation method")
        # children.append(mutated_child1)
        # children.append(mutated_child2)
        # adding local search (extra step for ma algo)
        for mutated_child in [mutated_child1, mutated_child2]:
            if len(children) == children_count:
                break

            if len(children) in local_search_indices:
                # improved_child, local_ev = local_search(mutated_child, objective_func,low, high, step_size, max_iterations)
                improved_child, local_ev = local_search_func(mutated_child, objective_func,low, high, step_size, max_iterations)
                evaluations += local_ev
                children.append(improved_child)
            else:
                children.append(mutated_child)

    return (elites + children[:children_count]), evaluations

def run_algorithm(population, objective_func,generations, elitism_rate,tournament_size, low, high,sigma, mutation_rate,
                  # if ma algo
                  use_local_search=False,step_size=None, max_iterations=3,max_evaluations=None,crossover_rate=0.9,rng=None,
                  crossover_method="single_point",mutation_method="gaussian",
                  local_search_rate=1.0,local_search_func=local_search,initial_evaluations=0,local_search_max_evals=None,survivor_method="elitist",selection_method="tournament"):
    if survivor_method not in ("elitist","generational","best_of_both"):
        raise ValueError("Invalid survivor method")
    if selection_method not in ("tournament","rank"):
        raise ValueError("Invalid selection method")
    if not 0 <= elitism_rate < 1:
        raise ValueError("Invalid elitism rate")
    if survivor_method != "elitist":
        elitism_rate = 0
    if rng is None:
        rng = random.Random()
    if not 0 <= local_search_rate <= 1:
        raise ValueError("invalid local search rate")
    if initial_evaluations < 0:
        raise ValueError("invalid initial evaluations")
    if max_evaluations is not None:
        if initial_evaluations + len(population) > max_evaluations:
            raise ValueError("evaluation budget is too small")

    population = copy.deepcopy(population)
    start = time.perf_counter()
    scores = fitness(objective_func, population)
    evaluations = initial_evaluations + len(population)
    best_fitness = min(scores)
    best_individual = population[scores.index(best_fitness)].copy()
    best_over_gens = [best_fitness]
    evaluations_over_gens = [evaluations]
    gen_cost = len(population)

    if use_local_search:
        children_count = len(population) - int(len(population) * elitism_rate)
        local_search_count = int(children_count * local_search_rate)
        if local_search_count > 0 and max_evaluations is not None:
            if local_search_func == local_search:
                local_cost = 1 + 2 * len(population[0]) * max_iterations
            else:
                if local_search_max_evals is None or local_search_max_evals < 1:
                    raise ValueError("Specify local search evaluation cost")
                local_cost = local_search_max_evals
            gen_cost += local_search_count * local_cost

    for i in range(generations):
        if max_evaluations is not None:
            if evaluations + gen_cost > max_evaluations:
                break
        old_population,old_scores = population,scores
        population,local_ev = evolve(population, scores, objective_func,elitism_rate, tournament_size,low, high, sigma, mutation_rate,crossover_rate,rng,use_local_search, step_size, max_iterations,
        crossover_method,mutation_method, local_search_rate,local_search_func,selection_method)
        evaluations += local_ev
        scores = fitness(objective_func, population)
        evaluations += len(population)
        # reuse parent scores to avoid extra evaluations
        if survivor_method == "best_of_both":
            candidates = old_population + population
            candidate_scores = old_scores + scores
            indices = sorted(range(len(candidates)),key=lambda i:candidate_scores[i])[:len(old_population)]
            population = [candidates[i].copy() for i in indices]
            scores = [candidate_scores[i] for i in indices]
        current_best = min(scores)
        if current_best < best_fitness:
            best_fitness = current_best
            best_individual = population[scores.index(current_best)].copy()

        best_over_gens.append(best_fitness)
        evaluations_over_gens.append(evaluations)

    end= time.perf_counter()
    execution_time = end - start
    return best_individual, best_fitness, best_over_gens, evaluations,evaluations_over_gens, execution_time