import random
from selection import tournament_selection, rank_selection


def rosenbrock(x):
    return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
               for i in range(len(x) - 1))


def make_pop():
    # same population as the manual example: P1, P2, P3, P4
    return [[0, 0], [1, 2], [-1, 1], [2, 2]]


METHODS = [tournament_selection, rank_selection]


def test_T00_fitness_matches_manual():
    assert [rosenbrock(p) for p in make_pop()] == [1, 100, 4, 401]
    assert rosenbrock([1, 1]) == 0


def test_T01_normal_number_of_parents():
    for method in METHODS:
        parents = method(make_pop(), rosenbrock, 2, rng=random.Random(42))
        assert len(parents) == 2, method.__name__


def test_T02_edge_full_tournament_returns_best():
    parents = tournament_selection(make_pop(), rosenbrock, 10,
                                   tournament_size=4, rng=random.Random(1))
    assert all(p == [0, 0] for p in parents)  # P1 is always the best


def test_T03_parents_are_independent_copies():
    for method in METHODS:
        pop = make_pop()
        parents = method(pop, rosenbrock, 3, rng=random.Random(7))
        parents[0][0] = 999
        assert pop == make_pop(), method.__name__


def test_T04_same_seed_same_result():
    for method in METHODS:
        a = method(make_pop(), rosenbrock, 5, rng=random.Random(123))
        b = method(make_pop(), rosenbrock, 5, rng=random.Random(123))
        assert a == b, method.__name__


def test_T05_probabilities_match_manual_trace():
    n = 20000
    rank = rank_selection(make_pop(), rosenbrock, n, rng=random.Random(0))
    tour = tournament_selection(make_pop(), rosenbrock, n,
                                tournament_size=2, rng=random.Random(0))
    assert abs(rank.count([0, 0]) / n - 0.4) < 0.02   # manual: 4/10
    assert abs(tour.count([0, 0]) / n - 0.5) < 0.02   # manual: 3 of 6 pairs contain P1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "PASS")