from operators import crossover 
from operators_experiments import  crossover_two_point, crossover_arithmetic, crossover_uniform  , mutate_uniform , mutate_boundary

from operators import mutate
import random
def test_crossover_length():
    rng=random.Random(42)
    c1,c2=crossover([1,2],[3,4],1,rng)
    assert len(c1)==len(c2)==2

def test_crossover_two_point_length():
    rng=random.Random(42)
    c1,c2=crossover_two_point([1,2,5,6],[3,4,7,8],1,rng)
    assert len(c1)==len(c2)

def test_crossover_arithmetic_length():
    rng=random.Random(42)
    c1,c2=crossover_arithmetic([1,2,5,6],[3,4,7,8],1,rng)
    assert len(c1)==len(c2)

def test_crossover_uniform_length():
    rng=random.Random(42)
    c1,c2=crossover_uniform([1,2,5,6],[3,4,7,8],1,rng)
    assert len(c1)==len(c2)

def test_crossover_rate0():
    rng=random.Random(42)
    p1=[1,2]
    p2=[3,4]
    c1,c2=crossover(p1,p2,0,rng)
    assert c1==p1 and c2==p2

def test_crossover_two_point_rate0():
    rng=random.Random(42)
    p1=[0,0,0,0,0]
    p2=[1,1,1,1,1]
    c1,c2=crossover_two_point(p1,p2,0,rng)
    assert c1==p1 and c2==p2

def test_crossover_two_point_rate1():
    rng=random.Random(42)
    p1=[0,0,0,0,0]
    p2=[1,1,1,1,1]
    c1,c2=crossover_two_point(p1,p2,1,rng)
    assert c1!=p1 and c2!=p2 and c1 != p2 and c2 != p1

def test_crossove_arithmetic_same():
    rng=random.Random(42)
    p1=[1,2,3,4,5]
    p2=[1,2,3,4,5]
    c1,c2=crossover_arithmetic(p1,p2,1,rng)
    assert c1==p1 and c2==p2 and c1 is not p1 and c2 is not  p2 

def test_crossove_uniform_same():
    rng=random.Random(42)
    p1=[1,2,3,4,5]
    p2=[1,2,3,4,5]
    c1,c2=crossover_uniform(p1,p2,1,rng)
    assert c1==p1 and c2==p2 and c1 is not p1 and c2 is not  p2 

def test_crossove_uniform_notsame():
    rng=random.Random(42)
    p1= [0,0,0,0,0]
    p2= [1,1,1,1,1]
    c1,c2=crossover_uniform(p1,p2,1,rng)
    for x in range(len(p1)):
        assert c1[x]+c2[x] == p1[x]+p2[x]

def test_crossover_rate0_instance():
    rng=random.Random(42)
    p1=[1,2]
    p2=[3,4]
    c1,c2=crossover(p1,p2,0,rng)
    assert c1 is not p1 and c2 is not p2 and c1 == p1 and c2 == p2

def test_crossover_uniform_rate0_instance():
    rng=random.Random(42)
    p1=[1,2,5,6]
    p2=[3,4,7,8]
    c1,c2=crossover_uniform(p1,p2,0,rng)
    assert c1 is not p1 and c2 is not p2 and c1 == p1 and c2 == p2

def test_crossover_two_point_rate0_instance():
    rng=random.Random(42)
    p1=[1,2,5,6]
    p2=[3,4,7,8]
    c1,c2=crossover_two_point(p1,p2,0,rng)
    assert c1 is not p1 and c2 is not p2 and c1 == p1 and c2 == p2

def test_mutate_rate0():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate(p1,-5,5,0.5,0,rng)
    assert m1==p1 and p1 is not m1

def test_mutate_uniform_rate0():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate_uniform(p1,-5,5,0,rng)
    assert m1==p1 and p1 is not m1

def test_mutate_boundary_rate0():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate_boundary(p1,-5,5,0,rng)
    assert m1==p1 and p1 is not m1

def test_mutate_rate1():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate(p1,-5,5,0.5,1,rng)
    assert m1!=p1 and p1 is not m1

def test_mutate_uniform_rate1():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate_uniform(p1,-5,5,1,rng)
    assert m1!=p1 and p1 is not m1

def test_mutate_boundary_rate1():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate_boundary(p1,-5,5,1,rng)
    assert m1!=p1 and p1 is not m1

def test_mutate_oregin():
    rng=random.Random(42)
    p1 = [1,2]
    p2=p1.copy()
    m1 = mutate(p1,-5,5,0.5,1,rng)
    assert p2==p1

def test_mutate_uniform_oregin():
    rng=random.Random(42)
    p1 = [1,2]
    p2=p1.copy()
    m1 = mutate_uniform(p1,-5,5,1,rng)
    assert p2==p1

def test_mutate_boundary_oregin():
    rng=random.Random(42)
    p1 = [1,2]
    p2=p1.copy()
    m1 = mutate_boundary(p1,-5,5,1,rng)
    assert p2==p1

def test_mutate_uniform_range():
    rng=random.Random(42)
    p1 = [1,2]
    low = -9
    high = 9
    m1 = mutate_uniform(p1,low,high,1,rng)
    assert all(x >= low 
    and x <= high for x in m1) 

def test_mutate_boundary_range():
    rng=random.Random(42)
    p1 = [1,2]
    low = -9
    high = 9
    m1 = mutate_boundary(p1,low,high,1,rng)
    assert all(x == low 
    or x == high for x in m1) 

def test_sigma_large():
    rng=random.Random(42)
    p1 = [1,2]
    m1 = mutate(p1,-5,5,100,1,rng)
    assert all(x >=-5 and x<=5 for x in m1 )

def test_crossover_arithmetic_range():
    rng=random.Random(42)
    p1 = [1,2,5,6]
    p2 = [3,4,7,8]
    c1,c2=crossover_arithmetic(p1,p2,1,rng)
    assert all(x >= min(p1[index],p2[index]) 
    and x <= max(p1[index],p2[index]) for index,x in enumerate(c1)) and all(x >= min(p1[index],p2[index]) 
    and x <= max(p1[index],p2[index]) for index,x in enumerate(c2))
