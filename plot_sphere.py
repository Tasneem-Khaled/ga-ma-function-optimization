import os

import numpy as np
import matplotlib.pyplot as plt

from config import BOUNDS
from benchmarks.sphere import sphere

low, high = BOUNDS["sphere"]
n = 150
x = np.linspace(low, high, n)
y = np.linspace(low, high, n)
X, Y = np.meshgrid(x, y)
Z = np.array([[sphere([a, b]) for a, b in zip(row_x, row_y)] for row_x, row_y in zip(X, Y)])

fig = plt.figure(figsize=(14, 6))

ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True)
ax1.scatter([0], [0], [0], color="red", s=70, label="global minimum (0, 0, 0)")
ax1.set_title("Sphere function: f(x, y) = x^2 + y^2")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_zlabel("f(x, y)")
ax1.legend(loc="upper center")

ax2 = fig.add_subplot(1, 2, 2)
cf = ax2.contourf(X, Y, Z, levels=30, cmap="viridis")
fig.colorbar(cf, ax=ax2, label="f(x, y)")
ax2.plot(0, 0, "r*", markersize=16, label="global minimum (0, 0)")
ax2.set_title("Contour view of the Sphere function")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
ax2.set_aspect("equal")
ax2.legend(loc="upper right")

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/sphere_plot.png", dpi=200)
print("saved figures/sphere_plot.png")
