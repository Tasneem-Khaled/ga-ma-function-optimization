import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from population import individual, population

LOW, HIGH = -5.12, 5.12


def check(name, ok):
    print(("OK: " if ok else "WRONG: ") + name)
    return ok


pop = population(4, 2, LOW, HIGH)
big = population(200, 5, LOW, HIGH)

random.seed(7)
same_a = population(4, 2, LOW, HIGH)
random.seed(7)
same_b = population(4, 2, LOW, HIGH)

copy_test = population(4, 2, LOW, HIGH)
copy_test[0][0] = 99.0

results = [
    check("population has 4 solutions", len(pop) == 4),
    check("each solution has 2 numbers", all(len(s) == 2 for s in pop)),
    check("all numbers are floats", all(isinstance(g, float) for s in pop for g in s)),
    check("all numbers inside the bounds", all(LOW <= g <= HIGH for s in pop for g in s)),
    check("200 x 5 numbers inside the bounds", all(LOW <= g <= HIGH for s in big for g in s)),
    check("random.seed(7) twice gives the same population", same_a == same_b),
    check("changing one solution does not change another", copy_test[1][0] != 99.0),
    check("individual() returns the requested length", len(individual(3, LOW, HIGH)) == 3),
]
print("all population tests passed" if all(results) else "SOMETHING FAILED")
