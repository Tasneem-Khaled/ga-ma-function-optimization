
import sys 
import os 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from operators import  crossover_arithmetic,mutate
from benchmarks.rastrigin import rastrigin
from benchmarks.ackley import ackley
from benchmarks.schwefel import schwefel
from benchmarks.griewank import griewank
from operators_experiments import  crossover_two_point, crossover, crossover_uniform  , mutate_uniform , mutate_boundary
import random

if __name__ == "__main__" :
    rng = random.Random(42)
    p1 =[-0.9,1]
    p2 = [0.5,4]
    p3 = [0.8,1,2,5.1]
    p4 = [3,4,2,1.8]
    c1 , c2 = crossover(p1,p2,1.0,rng)
    print("cross over for p1 =[-0.9,1] and p2 = [0.5,4] : c1 = ",c1,"c2 = ",c2 , "rate = 1.0")
    c3 , c4 = crossover(p1,p2,0.0,rng)
    print("cross over for p1 =[-0.9,1] and p2 = [0.5,4] : c1 = ",c3,"c2 = ",c4 , "rate = 0.0")
    c5 , c6 = crossover(p1,p2,0.5,rng)
    print("cross over for p1 =[-0.9,1] and p2 = [0.5,4] : c1 = ",c5,"c2 = ",c6 , "rate = 0.5")
    c7 , c8 = crossover(p1,p2,0.5,rng)
    print("cross over for p1 =[-0.9,1] and p2 = [0.5,4] : c1 = ",c7,"c2 = ",c8 , "rate = 0.5")
    ch1 , ch2 = crossover_two_point(p3,p4,0.0,rng)
    print("cross over two point for p1 =[0.8,1,2,5.1] and p2 = [3,4,2,1.8] : c1 = ",ch1,"c2 = ",ch2 , "rate = 0.0")
    ch3 , ch4 = crossover_two_point(p3,p4,1.0,rng)
    print("cross over two point for p1 =[0.8,1,2,5.1] and p2 = [3,4,2,1.8] : c1 = ",ch3,"c2 = ",ch4 , "rate = 1.0")
    chi1 , chi2 = crossover_arithmetic(p3,p4,0.0,rng)
    print("cross over arithmetic for p1 =[0.8,1,2,5.1] and p2 = [3,4,2,1.8] : c1 = ",chi1,"c2 = ",chi2 , "rate = 0.0")
    chi3 , chi4 = crossover_arithmetic(p3,p4,1.0,rng)
    print("cross over arithmetic for p1 =[0.8,1,2,5.1] and p2 = [3,4,2,1.8] : c1 = ",chi3,"c2 = ",chi4 , "rate = 1.0")
    chil1 , chil2 = crossover_uniform(p3,p4,0.0,rng)
    print("cross over uniform for p1 =[0.8,1,2,5.1] and p2 = [3,4,2,1.8] : c1 = ",chil1,"c2 = ",chil2 , "rate = 0.0")
    chil3 , chil4 = crossover_uniform(p3,p4,1.0,rng)
    print("cross over uniform for p1 =[0.8,1,2,5.1] and p2 = [3,4,2,1.8] : c1 = ",chil3,"c2 = ",chil4 , "rate = 1.0")
    
    m1 = mutate(c1,-5,5,0.5,0.0,rng)
    print("mutate for c1 =  [-0.9, 4]  : m1 = ",m1, "rate = 0.0, sigma = 0.5, low bound = -5, high bound = 5 ")
    m2 = mutate(c1,-5,5,0.5,1.0,rng)
    print("mutate for c1 =  [-0.9, 4]  : m1 = ",m2, "rate = 1.0, sigma = 0.5, low bound = -5, high bound = 5 ")
    m9 = mutate(c1,-5,5,0.7,1.0,rng)
    print("mutate for c1 =  [-0.9, 4]  : m1 = ",m9, "rate = 1.0, sigma = 0.5, low bound = -5, high bound = 5 ")
    
    m3 = mutate(c1,-5,5,0.0,1.0,rng)
    print("mutate for c1 =  [-0.9, 4]  : m1 = ",m3, "rate = 1.0, sigma = 0.0, low bound = -5, high bound = 5 ")
    m4 = mutate(c1,-5,5,100,1.0,rng)
    print("mutate for c1 =  [-0.9, 4]  : m1 = ",m4, "rate = 1.0, sigma = 100, low bound = -5, high bound = 5 ")
    
    m5 = mutate_uniform(c1,-5,5,0.0,rng)
    print("mutate uniform for c1 =  [-0.9, 4]  : m1 = ",m5, "rate = 0.0, low bound = -5, high bound = 5 ")
    m6 = mutate_uniform(c1,-5,5,1.0,rng)
    print("mutate uniform for c1 =  [-0.9, 4]  : m1 = ",m6, "rate = 1.0, low bound = -5, high bound = 5 ")
    m7 = mutate_boundary(c1,-5,5,0.0,rng)
    print("mutate boundary for c1 =  [-0.9, 4]  : m1 = ",m7, "rate = 0.0, low bound = -5, high bound = 5 ")
    m8 = mutate_boundary(c1,-5,5,1.0,rng)
    print("mutate boundary for c1 =  [-0.9, 4]  : m1 = ",m8, "rate = 1.0, low bound = -5, high bound = 5 ")



    parent1 = [-1.0,1.0]
    parent2 = [0.5,0.5]
    child1,child2 = crossover(parent1,parent2,1.0,rng)
    min1 = rastrigin(child1)
    ackl1 = ackley(child1)
    sh1 = schwefel(child1)
    gri1 = griewank(child1)
    print("fitness rastrigin on crossover",min1)
    print("fitness ackley on crossover",ackl1)
    print("fitness schwefel on crossover",sh1)
    print("fitness griewank on crossover",gri1)
    child3,child4 = crossover_arithmetic(parent1,parent2,1.0,rng)
    min2 = rastrigin(child3)
    ackl2 = ackley(child3)
    print("fitness  rastrigin on crossover_arithmetic",min2)
    print("fitness ackley on crossover_arithmetic",ackl2)
    child5,child6 = crossover_two_point(parent1,parent2,1.0,rng)
    min3 = rastrigin(child5)
    ackl3 = ackley(child5)
    print("fitness rastrigin on crossover_two_point",min3)
    print("fitness ackley on crossover_two_point",ackl3)
    child7,child8 = crossover_uniform(parent1,parent2,1.0,rng)
    min4 = rastrigin(child7)
    ackl4 = ackley(child7)
    print("fitness rastrigin on crossover_uniform",min4)
    print("fitness ackley on crossover_uniform",ackl4)
    children1 = [3,1.2]
    mu1 = mutate(children1,-5,5,0.5,1,rng)
    r1 = rastrigin(mu1)
    ac1 = ackley(mu1)
    print("fitness rastrigin on mutate",r1)
    print("fitness ackley on mutate",ac1)
    mu2 = mutate_boundary(children1,-5,5,1,rng)
    r2 = rastrigin(mu2)
    ac2 = ackley(mu2)
    print("fitness rastrigin on mutate_boundary",r2)
    print("fitness ackley on mutate_boundary",ac1)
    mu3 = mutate_uniform(children1,-5,5,1,rng)
    r3 = rastrigin(mu3)
    ac3= ackley(mu3)
    print("fitness rastrigin on mutate_uniform",r3)
    print("fitness ackley on mutate_uniform",ac3)
    print("____________________________________________***************")
    rng1 = random.Random(40)
    parent3 = [-1.0,1.0]
    parent4 = [0.5,0.5]
    child1,child2 = crossover(parent3,parent4,1.0,rng1)
    min1 = rastrigin(child1)

    print("fitness rastrigin on crossover",min1)
    child3,child4 = crossover_arithmetic(parent3,parent4,1.0,rng1)
    min2 = rastrigin(child3)
    print("fitness rastrigin on crossover_arithmetic",min2)
    child5,child6 = crossover_two_point(parent3,parent4,1.0,rng1)
    min3 = rastrigin(child5)
    print("fitness rastrigin on crossover_two_point",min3)
    child7,child8 = crossover_uniform(parent3,parent4,1.0,rng1)
    min4 = rastrigin(child7)
    print("fitness rastrigin on crossover_uniform",min4)
    children2 = [3,1.2]
    mu1 = mutate(children1,-5,5,0.5,1,rng1)
    r1 = rastrigin(mu1)
    print("fitness rastrigin on mutate",r1)
    mu2 = mutate_boundary(children1,-5,5,1,rng1)
    r2 = rastrigin(mu2)
    print("fitness rastrigin on mutate",r2)
    mu3 = mutate_uniform(children1,-5,5,1,rng1)
    r3 = rastrigin(mu3)
    print("fitness rastrigin on mutate",r3)

    print("____________________________________________***************")

