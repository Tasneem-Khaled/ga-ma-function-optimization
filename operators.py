import random 
LOW_BOUND = -5.12
HIGH_BOUND = 5.12

GLOBAL_MIN = 0
def mutate (individual,low=LOW_BOUND,high=HIGH_BOUND,sigma=0.5,mutation_rate=0.4):
    mutated = individual[:]
    if not mutated or random.random() > mutation_rate:
        return mutated
    index = random.randrange(len(mutated))
    new_value = mutated[index] + random.gauss(0,sigma)
    mutated[index] = max(low,min(high,new_value))
    return mutated


def crossover(parent1,parent2):
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length.")
    point = len(parent1) // 2
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1,child2


if __name__ == "__main__" :
    p1 =[-0.9,1,0.5,5,4]
    p2 = [0.5,4,2,-1.8,3.7]
    c1,c2 = crossover(p1,p2)
    m1= mutate(c1)
    m2 = mutate(c2)
    print("crossover",c1,c2)
    print("mutated",m1)
    print("mutated",m2)