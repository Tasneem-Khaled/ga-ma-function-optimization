from config import BOUNDS, DIMENSIONS, POP_SIZE, SEEDS
import random
from population import initial_population , population

from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.griewank import griewank
from benchmarks.schwefel import schwefel

FUNCTIONS = {
    "sphere": sphere,
    "rosenbrock": rosenbrock,
    "rastrigin": rastrigin,
    "ackley": ackley,
    "griewank": griewank,
    "schwefel": schwefel,
}

def main():
    for func_name, func in FUNCTIONS.items():
        for seed in SEEDS:
            rng = random.Random(seed)
            pop = population(POP_SIZE, DIMENSIONS, BOUNDS[func_name], rng)
            ga_pop = [ind[:] for ind in pop]
            ma_pop = [ind[:] for ind in pop]
            print(func_name, seed, len(ga_pop), len(ma_pop))

if __name__ == "__main__":
    main()