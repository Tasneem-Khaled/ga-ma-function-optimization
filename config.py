BOUNDS = {
    "sphere":     (-5.12, 5.12),
    "rosenbrock": (-5.0, 10.0),
    "rastrigin":  (-5.12, 5.12),
    "ackley":     (-5.0, 10.0),
    "griewank":   (-600.0, 600.0),
    "schwefel":   (-500.0, 500.0),
}

DIMENSIONS = 2
POP_SIZE = 50
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
TOURNAMENT_SIZE = 2
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.1
SIGMA_FRACTION = 0.05      
ELITE_FRACTION = 0.1
LS_FRACTION = 0.2         
LS_STEP_FRACTION = 0.01    
LS_ITERATIONS = 3
MAX_EVALUATIONS = 10000