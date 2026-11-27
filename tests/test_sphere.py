import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.sphere import BOUNDS, REFERENCE_F, reference_x, sphere

TOL = 1e-12

def check(name, ok):
    print(("OK: " if ok else "WRONG: ") + name)
    return ok

def close(got, expected):
    return abs(got - expected) < TOL

x_before = [1.0, 2.0]
sphere(x_before)

results = [
    check("sphere([0, 0]) == 0", close(sphere([0.0, 0.0]), 0.0)),
    check("sphere([3, 4]) == 25", close(sphere([3.0, 4.0]), 25.0)),
    check("sphere([-3, 4]) == 25", close(sphere([-3.0, 4.0]), 25.0)),
    check("sphere([1, 2, 3]) == 14", close(sphere([1.0, 2.0, 3.0]), 14.0)),
    check("sphere([0.5, 0.5]) == 0.5", close(sphere([0.5, 0.5]), 0.5)),
    check("reference_x(2) gives the optimum", close(sphere(reference_x(2)), REFERENCE_F)),
    check("reference_x(5) has 5 numbers", len(reference_x(5)) == 5),
    check("bounds are a (lower, upper) pair", len(BOUNDS) == 2 and BOUNDS[0] < BOUNDS[1]),
    check("sphere does not change its input", x_before == [1.0, 2.0]),
]

print("all sphere tests passed" if all(results) else "SOMETHING FAILED")
