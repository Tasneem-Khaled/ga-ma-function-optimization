import numpy as np

BOUNDS = (-500, 500)
REFERENCE_F = 0.0

def reference_x(d):
  #return the reference optimal point
  return np.array([420.9687462275036] * d)

def schwefel(x):
  #calculate the objective value
  x = np.array(x)
  d = len(x)

  result = 418.9828872724338 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))

  return result

if __name__ == "__main__":
  print(schwefel([420, 400]))  #Parent testcase
  print(schwefel([420, 420]))  #Improved child after Mutation & Local Search
  print(schwefel([420.9687462275036, 420.9687462275036])) #global min
