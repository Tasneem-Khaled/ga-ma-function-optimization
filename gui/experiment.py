import sys
import random
import math
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.griewank import griewank
from benchmarks.schwefel import schwefel

FUNCTIONS = dict(sphere=sphere,rosenbrock=rosenbrock,rastrigin=rastrigin,
                 ackley=ackley,griewank=griewank,schwefel=schwefel)
from config import *
from engine import run_algorithm
from population import population,hybrid_population
from local_search import local_search,diagonal_search

DEFAULTS = dict(population_size=POP_SIZE,dimensions=DIMENSIONS,budget=MAX_EVALUATIONS,
    tournament_size=TOURNAMENT_SIZE,crossover_rate=CROSSOVER_RATE,mutation_rate=MUTATION_RATE,
    sigma_fraction=SIGMA_FRACTION,elitism_rate=ELITE_FRACTION,local_search_rate=LS_FRACTION,
    ls_step_fraction=LS_STEP_FRACTION,ls_iterations=LS_ITERATIONS,initialization="random",
    selection_method="tournament",survivor_method="elitist",crossover_method="single_point",
    mutation_method="gaussian",search_method="coordinate")


def run_experiment(names,seeds,algorithms,s):
    n,d,budget = s["population_size"],s["dimensions"],s["budget"]
    k,iters = s["tournament_size"],s["ls_iterations"]
    if not (4<=n<=250 and 2<=d<=8 and 1<=iters<=20 and 1<=budget<=50000):
        raise ValueError("Population 4-250, dimensions 2-8, iterations 1-20, budget up to 50000")
    rates = [s[key] for key in ("crossover_rate","mutation_rate","sigma_fraction","elitism_rate","local_search_rate","ls_step_fraction")]
    if not all(math.isfinite(v) and 0<=v<=1 for v in rates) or s["elitism_rate"]==1 or s["ls_step_fraction"]==0:
        raise ValueError("Rates must be in [0,1], elitism < 1 and step > 0")
    if not 2<=k<=n:
        raise ValueError("Tournament size must be between 2 and population size")
    if s["crossover_method"]=="two_point" and d<3:
        raise ValueError("Two-point needs at least 3 dimensions")
    hybrid = s["initialization"]=="hybrid"
    if budget < (3*n if hybrid else n):
        raise ValueError("Budget is too small for initialization")
    search = diagonal_search if s["search_method"]=="diagonal" else local_search
    cost = 1+2**d*iters if search==diagonal_search else None
    elite = s["elitism_rate"] if s["survivor_method"]=="elitist" else 0
    rows = []
    for name in names:
        low,high = BOUNDS[name]
        func = FUNCTIONS[name]
        for seed in seeds:
            rng = random.Random(seed)
            start = time.perf_counter()
            if hybrid: pop,initial = hybrid_population(n,d,(low,high),rng,func)
            else: pop,initial = population(n,d,(low,high),rng),0
            init_time = time.perf_counter()-start
            for alg in algorithms:
                best,fit,hist,ev,ev_hist,elapsed = run_algorithm(pop,func,budget//n,elite,k,low,high,
                    s["sigma_fraction"]*(high-low),s["mutation_rate"],use_local_search=alg=="MA",
                    step_size=s["ls_step_fraction"]*(high-low),max_iterations=iters,max_evaluations=budget,
                    crossover_rate=s["crossover_rate"],rng=random.Random(seed),crossover_method=s["crossover_method"],
                    mutation_method=s["mutation_method"],local_search_rate=s["local_search_rate"],local_search_func=search,
                    initial_evaluations=initial,local_search_max_evals=cost,survivor_method=s["survivor_method"],selection_method=s["selection_method"])
                assert ev<=budget and ev_hist[-1]==ev and hist[-1]==fit
                rows.append(dict(**{**s,"elitism_rate":elite},function=name,seed=seed,algorithm=alg,
                    best_individual=list(map(float,best)),best_fitness=float(fit),best_over_gens=list(map(float,hist)),
                    evaluations=ev,evaluations_over_gens=ev_hist,generations=len(hist)-1,
                    execution_time=elapsed,initialization_time=init_time,initial_evaluations=initial))
    return rows
