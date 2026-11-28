import math

BOUNDS =(-5.12,5.12)
REFERENCE_F = 0.0

def reference_x(d):
    lst = [0 for x in range(d)]
    return lst

def rastrigin(x):
    d = len(x)
    F_of_x = 10 * d
    for xi in x : 
        if xi < BOUNDS[0] or xi > BOUNDS[1] :
            raise ValueError(f"Value {xi}is outside ({BOUNDS[0]},{BOUNDS[1]})")
        F_of_x += (xi ** 2) - 10 * math.cos(2* math.pi *xi)
    return F_of_x

if __name__ == "__main__" :
    print("f(5.12,1) = ", rastrigin([5.12,1]))
    print("f(0,0) = ", rastrigin([0,0]))
    print("f(1,1) = ", rastrigin([1,1]))
    print("f(1,0) = ", rastrigin([1,0]))
    print(reference_x(4))