# try on all operators for engine
import sys 
import os 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import evolve,run_algorithm
from config import BOUNDS,DIMENSIONS,POP_SIZE,TOURNAMENT_SIZE,CROSSOVER_RATE,MUTATION_RATE,SIGMA_FRACTION,MAX_EVALUATIONS,ELITE_FRACTION
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.schwefel import schwefel
from benchmarks.griewank import griewank
from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from population import initial_population
import random



ga , ma = initial_population("sphere",42)
low = BOUNDS["sphere"][0]
high = BOUNDS["sphere"][1]
sigma = (high - low) * SIGMA_FRACTION
resultga = run_algorithm(ga,sphere,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma,MUTATION_RATE)
resultma = run_algorithm(ga,sphere,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma,MUTATION_RATE,use_local_search=True)
print("GA on first population sphere",resultga[0])
print("MA on first population sphere",resultma[0])

ga1 , ma1 = initial_population("rastrigin",42)
low1 = BOUNDS["rastrigin"][0]
high1 = BOUNDS["rastrigin"][1]
sigma1 = (high1 - low1) * SIGMA_FRACTION
resultga1 = run_algorithm(ga1,rastrigin,50,ELITE_FRACTION,TOURNAMENT_SIZE,low1,high1,sigma1,MUTATION_RATE)
resultma1 = run_algorithm(ga1,rastrigin,50,ELITE_FRACTION,TOURNAMENT_SIZE,low1,high1,sigma1,MUTATION_RATE,use_local_search=True)
print("GA on first population rastrigin",resultga1[0])
print("MA on first population rastrigin",resultma1[0])

ga2 , ma2 = initial_population("schwefel",42)
low2 = BOUNDS["schwefel"][0]
high2 = BOUNDS["schwefel"][1]
sigma2 = (high2 - low2) * SIGMA_FRACTION
resultga2 = run_algorithm(ga2,schwefel,50,ELITE_FRACTION,TOURNAMENT_SIZE,low2,high2,sigma2,MUTATION_RATE)
resultma2 = run_algorithm(ga2,schwefel,50,ELITE_FRACTION,TOURNAMENT_SIZE,low2,high2,sigma2,MUTATION_RATE,use_local_search=True)
print("GA on first population schwefel",resultga2[0])
print("MA on first population schwefel",resultma2[0])

ga3 , ma3 = initial_population("rosenbrock",42)
low3 = BOUNDS["rosenbrock"][0]
high3 = BOUNDS["rosenbrock"][1]
sigma3 = (high3 - low3) * SIGMA_FRACTION
resultga3 = run_algorithm(ga3,rosenbrock,50,ELITE_FRACTION,TOURNAMENT_SIZE,low3,high3,sigma3,MUTATION_RATE)
resultma3 = run_algorithm(ga3,rosenbrock,50,ELITE_FRACTION,TOURNAMENT_SIZE,low3,high3,sigma3,MUTATION_RATE,use_local_search=True)
print("GA on first population rosenbrock",resultga3[0])
print("MA on first population rosenbrock",resultma3[0])

ga4 , ma4 = initial_population("griewank",42)
low4 = BOUNDS["griewank"][0]
high4 = BOUNDS["griewank"][1]
sigma4 = (high4 - low4) * SIGMA_FRACTION
resultga4 = run_algorithm(ga4,griewank,50,ELITE_FRACTION,TOURNAMENT_SIZE,low4,high4,sigma4,MUTATION_RATE)
resultma4 = run_algorithm(ga4,griewank,50,ELITE_FRACTION,TOURNAMENT_SIZE,low4,high4,sigma4,MUTATION_RATE,use_local_search=True)
print("GA on first population griewank",resultga4[0])
print("MA on first population griewank",resultma4[0])

ga5 , ma5 = initial_population("ackley",42)
low5 = BOUNDS["ackley"][0]
high5 = BOUNDS["ackley"][1]
sigma5 = (high5 - low5) * SIGMA_FRACTION
resultga5 = run_algorithm(ga5,ackley,50,ELITE_FRACTION,TOURNAMENT_SIZE,low5,high5,sigma5,MUTATION_RATE)
resultma5 = run_algorithm(ga5,ackley,50,ELITE_FRACTION,TOURNAMENT_SIZE,low5,high5,sigma5,MUTATION_RATE,use_local_search=True)
print("GA on first population ackley",resultga5[0])
print("MA on first population ackley",resultma5[0])


import json 

results = {
    "ga": [resultga[1],resultga1[1],resultga2[1],resultga3[1],resultga4[1],resultga5[1]],
    "ma": [resultma[1],resultma1[1],resultma2[1],resultma3[1],resultma4[1],resultma5[1]]
}

with open("results.json","w")as f:
    json.dump(results,f)