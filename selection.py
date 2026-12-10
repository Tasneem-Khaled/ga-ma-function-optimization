import random
def tournament_selection(
        population,
        fitness_fn,
        parents_num,
        tournament_size = 3 ,
        rng = random
):
    parents = []
    for _ in range(parents_num) :
        group = rng.sample(population ,tournament_size )
        parents.append(min(group,key=fitness_fn)[:]) #independent copy
    return parents
