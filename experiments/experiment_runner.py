import csv
import json
import random
import statistics as stats
import sys
from pathlib import Path
from config import *
from engine import run_algorithm
from population import population
from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.griewank import griewank
from benchmarks.schwefel import schwefel

FUNCTIONS = dict(sphere=sphere,rosenbrock=rosenbrock,rastrigin=rastrigin,
                 ackley=ackley,griewank=griewank,schwefel=schwefel)

def run_experiments(folder,settings):
    quick = "--quick" in sys.argv
    names = ["sphere"] if quick else FUNCTIONS
    seeds = [SEEDS[0]] if quick else SEEDS
    budget = 1000 if quick else MAX_EVALUATIONS
    rows = []
    for name in names:
        low,high = BOUNDS[name]
        for seed in seeds:
            for experiment,setting,alg,changes in settings:
                options = dict(dimensions=DIMENSIONS,elitism_rate=ELITE_FRACTION,
                    tournament_size=TOURNAMENT_SIZE,crossover_rate=CROSSOVER_RATE,
                    mutation_rate=MUTATION_RATE,crossover_method="single_point",mutation_method="gaussian",
                    local_search_rate=LS_FRACTION,survivor_method="elitist",selection_method="tournament")
                options.update(changes)
                d = options.pop("dimensions")
                pop = population(POP_SIZE,d,(low,high),random.Random(seed))
                best,fit,hist,ev,ev_hist,elapsed = run_algorithm(pop,FUNCTIONS[name],budget//POP_SIZE,
                    low=low,high=high,sigma=SIGMA_FRACTION*(high-low),use_local_search=alg=="MA",
                    step_size=LS_STEP_FRACTION*(high-low),max_iterations=LS_ITERATIONS,max_evaluations=budget,
                    rng=random.Random(seed),**options)
                assert ev<=budget and hist[-1]==fit and ev_hist[-1]==ev
                rows.append(dict(experiment=experiment,setting=setting,function=name,seed=seed,algorithm=alg,
                    dimensions=d,budget=budget,population_size=POP_SIZE,initialization="random",
                    sigma_fraction=SIGMA_FRACTION,ls_step_fraction=LS_STEP_FRACTION,ls_iterations=LS_ITERATIONS,
                    **options,best_individual=list(map(float,best)),best_fitness=float(fit),
                    evaluations=ev,generations=len(hist)-1,execution_time=elapsed,
                    best_over_gens=list(map(float,hist)),evaluations_over_gens=ev_hist))
                print(name,seed,experiment,setting,alg,fit,ev)
    out = Path(__file__).resolve().parents[1]/"results"/folder
    if quick: out = out/"quick_test"
    out.mkdir(parents=True,exist_ok=True)
    (out/"raw_runs.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("experiment","setting","function","algorithm"))
        groups.setdefault(key,[]).append(r)
    summary = []
    for key,runs in groups.items():
        vals = [r["best_fitness"] for r in runs]
        summary.append(dict(zip(("experiment","setting","function","algorithm"),key),runs=len(vals),
            mean=stats.mean(vals),std=stats.stdev(vals) if len(vals)>1 else None,median=stats.median(vals),
            best=min(vals),worst=max(vals),median_time_s=stats.median(r["execution_time"] for r in runs),
            median_evaluations=stats.median(r["evaluations"] for r in runs),
            median_generations=stats.median(r["generations"] for r in runs)))
    for name,data in [("raw_runs.csv",rows),("summary.csv",summary)]:
        with (out/name).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader();writer.writerows(data)
    print(len(rows),"runs saved to",out)
    return rows
