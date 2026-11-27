import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.sphere import sphere


def check(name, got, expected):
    ok = got == expected
    print(("OK" if ok else "WRONG") + f": {name} -> got {got}, expected {expected}")
    return ok


results = [
    check("sphere([0, 0])", sphere([0.0, 0.0]), 0.0),
    check("sphere([3, 4])", sphere([3.0, 4.0]), 25.0),
    check("sphere([-3, 4])", sphere([-3.0, 4.0]), 25.0),
    check("sphere([1, 2, 3])", sphere([1.0, 2.0, 3.0]), 14.0),
    check("sphere([0.5, 0.5])", sphere([0.5, 0.5]), 0.5),
]
print("all sphere tests passed" if all(results) else "SOMETHING FAILED")
