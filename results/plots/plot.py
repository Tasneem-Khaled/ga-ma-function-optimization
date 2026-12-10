import json
import matplotlib.pyplot as plt 
import numpy as np

with open ("results.json")as f:
    data = json.load(f)

funcs = ['sphere','schwefel','rosenbrock','griewank','ackley','rastrigin']
ga = data["ga"]
ma = data["ma"]
w = 0.35
x = np.arange(len(funcs))
plt.bar(x - w/2,ga,width=w,label="GA")
plt.bar(x+w/2,ma,width=w,label="MA")
plt.xticks(x, funcs, rotation=30)
plt.legend()
plt.savefig("plot.png")
plt.show()
