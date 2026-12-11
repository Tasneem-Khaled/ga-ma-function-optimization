# %% py to import
import math
BOUNDS = (-600, 600) # (lower, upper)
REFERENCE_F = 0.0 #global min

def reference_x(d):
    return [0.0] * d

def griewank(x):
    summation = sum(xi ** 2 for xi in x)
    product = 1
    for i, xi in enumerate(x, start=1):
        product *= math.cos(xi / math.sqrt(i))
    return 1 + (summation / 4000) - product
# %%
if __name__ == "__main__":
    print(griewank([2, 1])) #parent testcase
    print(griewank([0.5, 0])) # improved child with mutation & local search
    print(griewank([0, 0])) # optimal (global min)