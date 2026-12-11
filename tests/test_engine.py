import random
from engine import run_algorithm
from population import population,hybrid_population
from local_search import local_search,diagonal_search
from selection import rank_selection


def test_budget():
    for survivor in ["elitist","generational","best_of_both"]:
        for selection in ["tournament","rank"]:
            for search in [None,local_search,diagonal_search]:
                for hybrid in [False,True]:
                    calls = [0]
                    def objective(x):
                        calls[0]+=1
                        return sum(v*v for v in x)
                    rng = random.Random(1)
                    if hybrid: pop,initial = hybrid_population(12,2,(-5,5),rng,objective)
                    else: pop,initial = population(12,2,(-5,5),rng),0
                    original = [x[:] for x in pop]
                    best,fit,hist,ev,ev_hist,_ = run_algorithm(pop,objective,100,.1,2,-5,5,.5,.1,
                        use_local_search=search is not None,local_search_rate=.5,max_evaluations=300,
                        rng=random.Random(1),initial_evaluations=initial,survivor_method=survivor,
                        selection_method=selection,local_search_func=search or local_search,
                        local_search_max_evals=13 if search==diagonal_search else None)
                    assert calls[0]==ev<=300 and ev_hist[0]==initial+len(pop)
                    assert hist[-1]==fit and ev_hist[-1]==ev and len(hist)==len(ev_hist)
                    assert all(a>=b for a,b in zip(hist,hist[1:]))
                    assert pop==original and all(-5<=x<=5 for x in best)
    print("36 budget/integration cases passed")


def test_rank_copy():
    pop = [[1],[2],[3]]
    parents = rank_selection(pop,lambda x:x[0],2,random.Random(1))
    assert len(parents)==2 and all(p in pop for p in parents)
    parents[0][0]=100
    assert pop==[[1],[2],[3]]


if __name__=="__main__":
    test_budget();test_rank_copy();print("All engine upgrade tests passed")
