# operators 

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
print("sigma , mutate_rate,crossover_rate")
resultga = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9)
resultma = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population sphere 0.5 , 0.1 ,0.9 ",resultga[0])
print("MA on first population sphere0.5 , 0.1 ,0.9",resultma[0])

resultga1 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.0,mutation_rate = 0.1,crossover_rate=0.9)
resultma1 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.0,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population sphere 0.0,0.1,0.9",resultga1[0])
print("MA on first population sphere 0.0,0.1,0.9",resultma1[0])

resultga10 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=1.0,mutation_rate = 0.1,crossover_rate=0.9)
resultma10 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=1.0,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population sphere 1.0,0.1,0.9",resultga10[0])
print("MA on first population sphere 1.0,0.1,0.9",resultma10[0])

resultga2 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.7)
resultma2 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.7,use_local_search=True)
print("GA on first population sphere 0.5,0.1,0.7",resultga2[0])
print("MA on first population sphere 0.5,0.1,0.7",resultma2[0])

resultga3 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.4)
resultma3 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.4,use_local_search=True)
print("GA on first population sphere 0.5,0.1,0.4",resultga3[0])
print("MA on first population sphere 0.5,0.1,0.4",resultma3[0])

resultga4 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.1)
resultma4 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.1,use_local_search=True)
print("GA on first population sphere 0.5,0.1,0.1",resultga4[0])
print("MA on first population sphere 0.5,0.1,0.1",resultma4[0])


resultga5 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.0)
resultma5 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.0,use_local_search=True)
print("GA on first population sphere 0.5,0.1,0.0",resultga5[0])
print("MA on first population sphere 0.5,0.1,0.0",resultma5[0])

resultga50 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.5,crossover_rate=0.9)
resultma50 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.5,crossover_rate=0.9,use_local_search=True)
print("GA on first population sphere 0.5,0.5,0.9",resultga50[0])
print("MA on first population sphere 0.5,0.5,0.9",resultma50[0])

resultga51 = run_algorithm(ga,sphere,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.9,crossover_rate=0.9)
resultma51 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.9,crossover_rate=0.9,use_local_search=True)
print("GA on first population sphere 0.5,0.9,0.9",resultga51[0])
print("MA on first population sphere 0.5,0.9,0.9",resultma51[0])

resultga510 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.9,mutation_rate = 0.9,crossover_rate=0.9)
resultma510 = run_algorithm(ga,sphere,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.9,mutation_rate = 0.9,crossover_rate=0.9,use_local_search=True)
print("GA on first population sphere 0.9,0.9,0.9",resultga510[0])
print("MA on first population sphere 0.9,0.9,0.9",resultma510[0])


print("###############")

print("sigma , mutate_rate,crossover_rate")
resultga = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9)
resultma = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population rastrigin 0.5 , 0.1 ,0.9 ",resultga[0])
print("MA on first population rastrigin0.5 , 0.1 ,0.9",resultma[0])

resultga1 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.0,mutation_rate = 0.1,crossover_rate=0.9)
resultma1 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.0,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population rastrigin 0.0,0.1,0.9",resultga1[0])
print("MA on first population rastrigin 0.0,0.1,0.9",resultma1[0])

resultga10 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=1.0,mutation_rate = 0.1,crossover_rate=0.9)
resultma10 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=1.0,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population rastrigin 1.0,0.1,0.9",resultga10[0])
print("MA on first population rastrigin 1.0,0.1,0.9",resultma10[0])

resultga2 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.7)
resultma2 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.7,use_local_search=True)
print("GA on first population rastrigin 0.5,0.1,0.7",resultga2[0])
print("MA on first population rastrigin 0.5,0.1,0.7",resultma2[0])

resultga3 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.4)
resultma3 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.4,use_local_search=True)
print("GA on first population rastrigin 0.5,0.1,0.4",resultga3[0])
print("MA on first population rastrigin 0.5,0.1,0.4",resultma3[0])

resultga4 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.1)
resultma4 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.1,use_local_search=True)
print("GA on first population rastrigin 0.5,0.1,0.1",resultga4[0])
print("MA on first population rastrigin 0.5,0.1,0.1",resultma4[0])


resultga5 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.0)
resultma5 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.0,use_local_search=True)
print("GA on first population rastrigin 0.5,0.1,0.0",resultga5[0])
print("MA on first population rastrigin 0.5,0.1,0.0",resultma5[0])

resultga50 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.5,crossover_rate=0.9)
resultma50 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.5,crossover_rate=0.9,use_local_search=True)
print("GA on first population rastrigin 0.5,0.5,0.9",resultga50[0])
print("MA on first population rastrigin 0.5,0.5,0.9",resultma50[0])

resultga51 = run_algorithm(ga,rastrigin,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.9,crossover_rate=0.9)
resultma51 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.9,crossover_rate=0.9,use_local_search=True)
print("GA on first population rastrigin 0.5,0.9,0.9",resultga51[1])
print("MA on first population rastrigin 0.5,0.9,0.9",resultma51[1])

resultga510 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.9,mutation_rate = 0.0,crossover_rate=0.0)
resultma510 = run_algorithm(ga,rastrigin,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.9,mutation_rate = 0.0,crossover_rate=0.0,use_local_search=True)
print("GA on first population rastrigin 0.9,0.0,0.0",resultga510[1])
print("MA on first population rastrigin 0.9,0.0,0.0",resultma510[1])

print("sigma , mutate_rate,crossover_rate")
resultga12 = run_algorithm(ga,rosenbrock,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9)
resultma12 = run_algorithm(ga,rosenbrock,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population rosenbrock 0.5 , 0.1 ,0.9 ",resultga12[1])
print("MA on first population rosenbrock 0.5 , 0.1 ,0.9",resultma12[1])
resultga120 = run_algorithm(ga,rosenbrock,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.2)
resultma120 = run_algorithm(ga,rosenbrock,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.2,use_local_search=True)
print("GA on first population rosenbrock 0.5 , 0.1 ,0.9 ",resultga120[1])
print("MA on first population rosenbrock 0.5 , 0.1 ,0.9",resultma120[1])

print("sigma , mutate_rate,crossover_rate")
resultga13 = run_algorithm(ga,ackley,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9)
resultma13 = run_algorithm(ga,ackley,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population ackley 0.5 , 0.1 ,0.9 ",resultga13[1])
print("MA on first population ackley 0.5 , 0.1 ,0.9",resultma13[1])
resultga13 = run_algorithm(ga,ackley,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.0,crossover_rate=0.0)
resultma13 = run_algorithm(ga,ackley,10,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.0,crossover_rate=0.0,use_local_search=True)
print("GA on first population ackley 0.5 , 0.0,0.0 ",resultga13[1])
print("MA on first population ackley 0.5 , 0.0,0.0",resultma13[1])


resultga22 = run_algorithm(ga,griewank,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9)
resultma22 = run_algorithm(ga,griewank,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.1,crossover_rate=0.9,use_local_search=True)
print("GA on first population griewank 0.5 , 0.1 ,0.9 ",resultga22[1])
print("MA on first population griewank 0.5 , 0.1 ,0.9",resultma22[1])

resultga220 = run_algorithm(ga,griewank,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.0,crossover_rate=0.0)
resultma220 = run_algorithm(ga,griewank,50,ELITE_FRACTION,TOURNAMENT_SIZE,low,high,sigma=0.5,mutation_rate = 0.0,crossover_rate=0.0,use_local_search=True)
print("GA on first population griewank 0.5 , 0.0 ,0.0 ",resultga220[1])
print("MA on first population griewank 0.5 , 0.0 ,0.0",resultma220[1])
