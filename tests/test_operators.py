from operators import crossover
from operators import mutate
def test_crossover_length():
    c1,c2=crossover([1,2],[3,4],1)
    assert len(c1)==len(c2)==2

def test_crossover_rate0():
    p1=[1,2]
    p2=[3,4]
    c1,c2=crossover(p1,p2,0)
    assert c1==p1 and c2==p2

def test_crossover_rate0_instance():
    p1=[1,2]
    p2=[3,4]
    c1,c2=crossover(p1,p2,0)
    assert c1 is not p1 and c2 is not p2

def test_mutate_rate0():
    p1 = [1,2]
    m1 = mutate(p1,-5,5,0.5,0)
    assert m1==p1 and p1 is not m1

def test_mutate_oregin():
    p1 = [1,2]
    p2=p1
    m1 = mutate(p1,-5,5,0.5,1)
    assert p2==p1.copy()

def test_sigma_large():
    p1 = [1,2]
    m1 = mutate(p1,-5,5,100,1)
    assert all(x >=-5 and x<=5 for x in m1 )
