import math
BOUNDS = (-5, 10)
REFERENCE_F = 0.0

def reference_x(d):
    return [0.0] * d
def ackley(x):

    n = len(x)

    sum_squares = sum(xi ** 2 for xi in x)

    sum_cosines = sum(math.cos(2 * math.pi * xi) for xi in x)

    term1 = -20 * math.exp(-0.2 * math.sqrt(sum_squares / n))

    term2 = -math.exp(sum_cosines / n)

    return term1 + term2 + 20 + math.e


if __name__ == "__main__":
    print(ackley([0, 0]))
    print(ackley([2, 3]))
    print(ackley([1, 1]))