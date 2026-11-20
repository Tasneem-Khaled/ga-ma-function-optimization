# from random import randint, random
#
#
# def fitness(individual, target):
#     total= sum(individual)
#     return abs(target-total)
#
#
# def grade(pop, target):
#     # total fitness for whole population
#     total_pop = [fitness(x, target) for x in pop]
#     return sum(total_pop) / (len(pop) * 1.0)
#
#
# def evolve(pop, target, retain=0.2, random_select=0.05, mutate=0.01):
#     graded = [ (fitness(x, target), x) for x in pop] # [(188, [1,2]) ...]
#     graded = [ x[1] for x in sorted(graded)]
#     retain_length = int(len(graded)*retain)
#     parents = graded[:retain_length]
#
#     # randomly add other individuals to promote genetic diversity
#     for individual in graded[retain_length:]: #80%
#         if random_select > random():
#             parents.append(individual)
#
#     # mutate some individuals
#     for individual in parents:
#         if mutate > random():#  [100,20,30,10,5]
#             pos_to_mutate = randint(0, len(individual)-1)# [0-4]
#             # this mutation is not ideal, because it
#             # restricts the range of possible values,
#             # but the function is unaware of the min/max
#             # values used to create the individuals,
#             individual[pos_to_mutate] = randint(
#                 min(individual), max(individual))
#
#     # crossover parents to create children
#     parents_length = len(parents) # 24
#     desired_length = len(pop) - parents_length # 76
#     children = []
#     while len(children) < desired_length:
#         male = randint(0, parents_length-1) # sol1
#         female = randint(0, parents_length-1) # sol2
#         if male != female:
#             male = parents[male] # [1,2,3,4,5]
#             female = parents[female] # [10,20,30,40,50]
#             half = round(len(male) / 2)
#             child = male[:half] + female[half:]
#             children.append(child)# [1,2,30,40,50]
#
#     parents.extend(children)
#     return parents