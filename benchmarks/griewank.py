import math
BOUNDS = (-600, 600) 
REFERENCE_F = 0.0 

def reference_x(d):
    return [0.0] * d

def griewank(x):
    summation = sum(xi ** 2 for xi in x)
    product = 1
    for i, xi in enumerate(x, start=1):
        product *= math.cos(xi / math.sqrt(i))
    return 1 + (summation / 4000) - product

if __name__ == "__main__":
    print(griewank([2, 1])) 
    print(griewank([0.5, 0])) 
    print(griewank([0, 0])) 