import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from population import individual, population

BOUNDS = (-5.12, 5.12)

def check(name, ok):
    print(("OK: " if ok else "WRONG: ") + name)
    return ok

pop = population(4, 2, BOUNDS, random.Random(1))
big = population(200, 5, BOUNDS, random.Random(1))
same_a = population(4, 2, BOUNDS, random.Random(7))
same_b = population(4, 2, BOUNDS, random.Random(7))
diff = population(4, 2, BOUNDS, random.Random(8))
copy_test = population(4, 2, BOUNDS, random.Random(1))
copy_test[0][0] = 99.0

results = [
    check("population has 4 solutions", len(pop) == 4),
    check("each solution has 2 numbers", all(len(s) == 2 for s in pop)),
    check("all numbers are floats", all(isinstance(g, float) for s in pop for g in s)),
    check("all numbers inside the bounds", all(BOUNDS[0] <= g <= BOUNDS[1] for s in pop for g in s)),
    check("200 x 5 numbers inside the bounds", all(BOUNDS[0] <= g <= BOUNDS[1] for s in big for g in s)),
    check("same seed gives the same population", same_a == same_b),
    check("different seeds give different populations", same_a != diff),
    check("changing one solution does not change another", copy_test[1][0] != 99.0),
    check("solutions are separate objects", len({id(s) for s in pop}) == 4),
    check("individual() returns the requested length", len(individual(3, BOUNDS, random.Random(1))) == 3),
]

print("all population tests passed" if all(results) else "SOMETHING FAILED")
