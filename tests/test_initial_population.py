import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from population import initial_population , hybrid_population , population
from config import BOUNDS
import random


a_ga, a_ma = initial_population("sphere", 1)
b_ga, b_ma = initial_population("sphere", 1)

print("Same seed gives same population:", a_ga == b_ga)
print("GA and MA start equal:", a_ga == a_ma)
print("First individual:", a_ga[0])


for name, (low, high) in BOUNDS.items():
    ga, ma = initial_population(name, 1)
    ok = all(low <= x <= high for ind in ga for x in ind)
    print(name, "size:", len(ga), "inside bounds:", ok)
    

def sphere(x):
    return sum(v * v for v in x)

rng = random.Random(1)
pop, evals = hybrid_population(50, 2, (-5.12, 5.12), rng, sphere)
print("Hybrid size:", len(pop))
print("Evals counted:", evals)
print("In bounds:", all(-5.12 <= v <= 5.12 for ind in pop for v in ind))
print("Best 15 are the best of the pool:", all(sphere(pop[0]) <= sphere(ind) for ind in pop[:15]))

assert len(population(4, 2, (-5.12, 5.12), random.Random(1))) == 4
assert len(population(1, 1, (-5.12, 5.12), random.Random(1))) == 1
assert [round(v, 3) for v in initial_population("sphere", 1)[0][0]] == [-3.744, 3.558]