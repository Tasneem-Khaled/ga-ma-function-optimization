import math
from itertools import product

from local_search import local_search

from benchmarks.ackley import ackley
from benchmarks.sphere import sphere
from benchmarks.rosenbrock import rosenbrock
from benchmarks.griewank import griewank
from benchmarks.rastrigin import rastrigin


def schwefel(x):
    d = len(x)
    return 418.9828872724338 * d - sum(
        xi * math.sin(math.sqrt(abs(xi))) for xi in x
    )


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


def test_step_size_experiments():

    lower_bound = -5.12
    upper_bound = 5.12
    starting_point = [3.0, 4.0]

    for percentage in [0.005, 0.01, 0.02]:

        step_size = percentage * (upper_bound - lower_bound)

        result, evaluations = local_search(
            starting_point,
            sphere,
            lower_bound,
            upper_bound,
            step_size=step_size,
            max_iterations=3
        )

        print("Step Size:", percentage * 100, "%")
        print("Initial Fitness:", sphere(starting_point))
        print("Final Fitness:", sphere(result))
        print("Function Evaluations:", evaluations)


def test_max_iterations_experiments():

    lower_bound = -5.12
    upper_bound = 5.12
    starting_point = [3.0, 4.0]

    for iterations in [1, 3, 5]:

        result, evaluations = local_search(
            starting_point,
            sphere,
            lower_bound,
            upper_bound,
            max_iterations=iterations
        )

        print("Max Iterations:", iterations)
        print("Initial Fitness:", sphere(starting_point))
        print("Final Fitness:", sphere(result))
        print("Function Evaluations:", evaluations)


def test_search_comparison():

    test_cases = [
        ("Ackley", ackley, -5, 10, [0.5, 0.5]),
        ("Sphere", sphere, -5.12, 5.12, [2.0, 2.0]),
        ("Rosenbrock", rosenbrock, -5, 10, [2.0, 2.0]),
        ("Griewank", griewank, -600, 600, [20.0, 20.0]),
        ("Rastrigin", rastrigin, -5.12, 5.12, [0.5, 0.5]),
        ("Schwefel", schwefel, -500, 500, [400.0, 400.0])
    ]

    for name, objective, lower_bound, upper_bound, starting_point in test_cases:

        step_size = 0.01 * (upper_bound - lower_bound)
        max_iterations = 3

        coordinate_result, coordinate_evaluations = local_search(
            starting_point,
            objective,
            lower_bound,
            upper_bound,
            step_size=step_size,
            max_iterations=max_iterations
        )

        diagonal_result, diagonal_evaluations = diagonal_search(
            starting_point,
            objective,
            lower_bound,
            upper_bound,
            step_size=step_size,
            max_iterations=max_iterations
        )

        print("\n", name)
        print("Initial Fitness:", objective(starting_point))
        print("Coordinate Fitness:", objective(coordinate_result))
        print("Coordinate Evaluations:", coordinate_evaluations)
        print("Diagonal Fitness:", objective(diagonal_result))
        print("Diagonal Evaluations:", diagonal_evaluations)

        assert objective(coordinate_result) <= objective(starting_point) + 1e-12
        assert objective(diagonal_result) <= objective(starting_point) + 1e-12