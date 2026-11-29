import copy
from time import time

import time

from selection import tournament_selection
from operators import crossover, mutate
from local_search import local_search

def fitness(objective_func, population):
    return [objective_func(x) for x in population]

def elitism(population, scores, elitism_rate):
    graded = sorted([(scores[i], population[i]) for i in range(len(population))])
    elitism_individuals = int(len(population) * elitism_rate)
    return [individual[1].copy() for individual in graded[:elitism_individuals]] # best individuals mn el population

def evolve(population, scores, objective_func, elitism_rate, tournament_size, low, high, sigma, mutation_rate,
           #MA parameters
           use_local_search=False, step_size=None, max_iterations=3, crossover_rate=None):
    elites = elitism(population, scores, elitism_rate)
    children_count = len(population) - len(elites)
    children = []
    evaluations = 0

    while len(children) < children_count:
        parents = tournament_selection(population, lambda x:scores[population.index(x)], 2, tournament_size,)   #adding rng here after fatma's edit
        parent1, parent2 = parents #packing and unpacking tuples ;)
        child1, child2 = crossover(parent1, parent2, crossover_rate)
        mutated_child1 = mutate(child1,low, high, sigma,mutation_rate)
        mutated_child2 = mutate(child2,low, high, sigma, mutation_rate)
        # children.append(mutated_child1)
        # children.append(mutated_child2)
        # adding local search (extra step for ma algo)
        for mutated_child in [mutated_child1, mutated_child2]:
            if len(children) == children_count:
                break

            if use_local_search:
                improved_child, local_ev = local_search(mutated_child, objective_func,low, high, step_size, max_iterations)
                evaluations += local_ev
                children.append(improved_child)
            else:
                children.append(mutated_child)
    return (elites + children[:children_count]), evaluations

def run_algorithm(population, objective_func,generations, elitism_rate,tournament_size, low, high,sigma, mutation_rate,
                  # if ma algo
                  use_local_search=False,step_size=None, max_iterations=3,max_evaluations=None):

    population = copy.deepcopy(population)
    start = time.perf_counter()
    scores = fitness(objective_func, population)
    evaluations = len(population)
    best_fitness = min(scores)
    best_individual = population[scores.index(best_fitness)].copy()
    best_over_gens = [best_fitness]
    gen_cost = len(population)

    if use_local_search:
        children_count = len(population) - int(len(population) * elitism_rate)
        local_cost = 1 + 2 * len(population[0]) * max_iterations
        gen_cost += children_count * local_cost
    for i in range(generations):
        if max_evaluations is not None:
            if evaluations + gen_cost > max_evaluations:
                break
        population,local_ev = evolve(population, scores, objective_func,elitism_rate, tournament_size,low, high, sigma, mutation_rate,use_local_search, step_size, max_iterations)
        evaluations += local_ev
        scores = fitness(objective_func, population)
        evaluations += len(population)
        current_best = min(scores)
        if current_best < best_fitness:
            best_fitness = current_best
            best_individual = population[scores.index(current_best)].copy()

        best_over_gens.append(best_fitness)

    end= time.perf_counter()
    execution_time = end - start
    return best_individual, best_fitness, best_over_gens, evaluations, execution_time