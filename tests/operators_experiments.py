import random 

def crossover_two_point(parent1,parent2,crossover_rate,crossover_rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length.")
    if crossover_rng.random() > crossover_rate :
        child1 = parent1[:]
        child2 = parent2[:] 
    else :
        point_1 = int(crossover_rng.random() * (int(len(parent1)/2)-1)) + 1
        point_2 = int(crossover_rng.random() * (len(parent1) - (point_1 + 1) )) + point_1 + 1 
        
        child1 = parent1[:point_1] + parent2[point_1:point_2] + parent1[point_2:]
        child2 = parent2[:point_1] + parent1[point_1:point_2] + parent2[point_2:]
    return child1,child2

def crossover_arithmetic(parent1,parent2,crossover_rate,crossover_rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length.")
    if crossover_rng.random() > crossover_rate :
        child1 = parent1[:]
        child2 = parent2[:] 
    else :
        child1 = parent1[:]
        child2 = parent2[:]
        alpha = crossover_rng.random()
        for index,x in enumerate(parent1):
            child1[index] = round(parent1[index] * alpha + parent2[index] * (1 - alpha),2)
            child2[index] = round(parent2[index] * alpha + parent1[index] * (1 - alpha),2)
    return child1,child2

def crossover_uniform(parent1,parent2,crossover_rate,crossover_rng):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length.")
    if crossover_rng.random() > crossover_rate :
        child1 = parent1[:]
        child2 = parent2[:] 
    else :
        child1 = parent1[:]
        child2 = parent2[:]
        for index,x in enumerate(parent1):
            alpha = crossover_rng.random()
            if alpha > 0.5:
                child1[index] = parent1[index]
                child2[index] = parent2[index]
            else :
                child1[index] = parent2[index]
                child2[index] = parent1[index]
    return child1,child2



def mutate_uniform (individual,low,high,mutation_rate,mutate_rng):
    mutated = individual[:]
    for index,x in enumerate(mutated):
        if mutate_rng.random() < mutation_rate:
            mutated[index] = round(mutate_rng.random() * (high-low) + low,2)
    return mutated

def mutate_boundary (individual,low,high,mutation_rate,mutate_rng):
    mutated = individual[:]
    for index,x in enumerate(mutated):
        if mutate_rng.random() < mutation_rate:
            mutated[index] = mutate_rng.choice([low,high])
    return mutated

if __name__ == "__main__" :
    rng = random.Random(42)
    p1 =[-0.9,1]
    p2 = [0.5,4]
    p3 = [0.8,1,2,5.1]
    p4 = [3,4,2,1.8]
    c3,c4 = crossover_two_point(p3,p4,0.9,rng)
    print("crossover_two_point",c3,c4)
    c5,c6 = crossover_arithmetic(p3,p4,0.9,rng)
    print("crossover_arithmetic",c5,c6)