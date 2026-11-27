def individual(length, bounds, rng):
    lower, upper = bounds
    return [rng.uniform(lower, upper) for _ in range(length)]

def population(count, length, bounds, rng):
    return [individual(length, bounds, rng) for _ in range(count)]
