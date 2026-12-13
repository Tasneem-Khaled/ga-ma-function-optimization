import math
import pytest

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


test_cases = [
    ("Ackley", ackley, (-5, 10), [0.5, 0.5]),
    ("Sphere", sphere, (-5.12, 5.12), [2.0, 2.0]),
    ("Rosenbrock", rosenbrock, (-5, 10), [2.0, 2.0]),
    ("Griewank", griewank, (-600, 600), [20.0, 20.0]),
    ("Rastrigin", rastrigin, (-5.12, 5.12), [0.5, 0.5]),
    ("Schwefel", schwefel, (-500, 500), [400.0, 400.0]),
]


@pytest.mark.parametrize(
    "name, objective, bounds, starting_point",
    test_cases
)
def test_local_search(name, objective, bounds, starting_point):

    lower_bound, upper_bound = bounds
    original = starting_point[:]

    step_size = 0.01 * (upper_bound - lower_bound)

    result, evaluations = local_search(
        starting_point,
        objective,
        lower_bound,
        upper_bound,
        step_size,
        max_iterations=3
    )

    initial_value = objective(original)
    final_value = objective(result)

    assert final_value <= initial_value + 1e-12

    assert all(
        lower_bound <= value <= upper_bound
        for value in result
    )

    assert starting_point == original

    assert evaluations >= 1
    assert evaluations <= 1 + 3 * len(original) * 2


def test_local_search_at_optimum():

    optimum = [0.0, 0.0]

    result, evaluations = local_search(
        optimum,
        sphere,
        -5.12,
        5.12,
        max_iterations=3
    )

    assert result == optimum
    assert evaluations >= 1

def test_t01_normal_case():
    start = [1.2, 1.2]
    point, evaluations = local_search(start, ackley, -5, 10)
    assert point == [0.9, 0.9]
    assert round(ackley(point), 4) == 3.7672
    assert evaluations == 13
    assert start == [1.2, 1.2]


def test_t02_edge_case():
    start = [9.95, 2.0]
    point, evaluations = local_search(start, ackley, -5, 10)
    assert point == [9.95, 2.0]
    assert evaluations == 4


def test_t03_reference():
    start = [0.0, 0.0]
    point, evaluations = local_search(start, ackley, -5, 10)
    assert point == [0.0, 0.0]
    assert ackley(point) < 1e-9
    assert evaluations == 5    