
BOUNDS = (-5.0, 10.0)
REFERENCE_F = 0.0


def reference_x(d):
    return [1.0] * d


def rosenbrock(x: list[float]) -> float:
    return sum(100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2
               for i in range(len(x) - 1))


if __name__ == "__main__":
    assert rosenbrock([1.0, 1.0]) == 0.0      # reference point
    assert rosenbrock([0.0, 0.0]) == 1.0      # second check
    print("Rosenbrock tests passed")
