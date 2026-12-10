from config import BOUNDS, DIMENSIONS, POP_SIZE
import random

def individual(length, bounds, rng):
    lower, upper = bounds
    return [rng.uniform(lower, upper) for _ in range(length)]

def population(count, length, bounds, rng):
    return [individual(length, bounds, rng) for _ in range(count)]

def initial_population(func_name, seed):
    rng = random.Random(seed)
    pop = population(POP_SIZE, DIMENSIONS, BOUNDS[func_name], rng)
    ga_pop = [ind[:] for ind in pop]
    ma_pop = [ind[:] for ind in pop]
    return ga_pop, ma_pop

def hybrid_population(count, length, bounds, rng, func):
    pool = population(2 * count, length, bounds, rng)
    pool.sort(key=func)
    n_best = int(0.3 * count)
    best = pool[:n_best]
    rest = population(count - n_best, length, bounds, rng)
    return best + rest, 2 * count