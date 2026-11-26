import math

LOW_BOUND = -5.12
HIGH_BOUND = 5.12

GLOBAL_MIN = 0
def rastrigin(x):
    d = len(x)
    F_of_x = 10 * d
    for xi in x : 
        if xi < LOW_BOUND or xi > HIGH_BOUND :
            xi = max(LOW_BOUND, min(HIGH_BOUND,xi))
            # raise ValueError(f"Value {xi}is outside ({LOW_BOUND},{HIGH_BOUNDE})")
        F_of_x += (xi ** 2) - 10 * math.cos(2* math.pi *xi)
    return F_of_x

if __name__ == "__main__" :
    print("f(5.12,0) = ", rastrigin([5.12,1]))
    print("f(7,1) = ", rastrigin([7,1]))
    print("f(0,0) = ", rastrigin([0,0]))
    print("f(1,1) = ", rastrigin([1,1]))
    print("f(1,0) = ", rastrigin([1,0]))