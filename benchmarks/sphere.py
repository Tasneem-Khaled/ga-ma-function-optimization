BOUNDS = (-5.12, 5.12)
REFERENCE_F = 0.0


def reference_x(d):
    return [0.0] * d


def sphere(x):
    return sum(value ** 2 for value in x)
