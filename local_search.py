from itertools import product
def local_search(individual, objective_function, lower_bound, upper_bound,
                step_size=None, max_iterations=3):

    if step_size is None:
        step_size = 0.01 * (upper_bound - lower_bound)

    current = individual[:]
    evaluations = 0
    current_value = objective_function(current)
    evaluations += 1

    for _ in range(max_iterations):

        improved = False

        for i in range(len(current)):

            best_neighbor = current[:]
            best_value = current_value

            for direction in [-1, 1]:

                neighbor = current[:]
                neighbor[i] += direction * step_size

                if lower_bound <= neighbor[i] <= upper_bound:

                    neighbor_value = objective_function(neighbor)
                    evaluations += 1

                    if neighbor_value < best_value:
                        best_neighbor = neighbor
                        best_value = neighbor_value

            if best_value < current_value:
                current = best_neighbor
                current_value = best_value
                improved = True

        if not improved:
            break

    return current,evaluations

def diagonal_search(
    individual,
    objective_function,
    lower_bound,
    upper_bound,
    step_size=None,
    max_iterations=3
):
    if step_size is None:
        step_size = 0.01 * (upper_bound - lower_bound)

    current = individual[:]
    current_value = objective_function(current)
    evaluations = 1

    directions = list(product([-1, 1], repeat=len(current)))

    for iteration in range(max_iterations):
        best_neighbor = current[:]
        best_value = current_value

        for direction in directions:
            neighbor = [
                current[i] + direction[i] * step_size
                for i in range(len(current))
            ]

            if all(lower_bound <= value <= upper_bound for value in neighbor):
                neighbor_value = objective_function(neighbor)
                evaluations += 1

                if neighbor_value < best_value:
                    best_neighbor = neighbor
                    best_value = neighbor_value

        if best_value < current_value:
            current = best_neighbor
            current_value = best_value
        else:
            break

    return current, evaluations