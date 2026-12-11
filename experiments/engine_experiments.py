from experiments.experiment_runner import run_experiments
from config import ELITE_FRACTION

if __name__ == "__main__":
    settings = []
    for rate in [0,.05,.1,.2]:
        for alg in ["GA","MA"]:
            settings.append(("elitism_rate",rate,alg,dict(elitism_rate=rate)))
    for rate in [0,.1,.2,.5,1]:
        settings.append(("local_search_rate",rate,"MA",dict(local_search_rate=rate)))
    for method in ["generational","elitist","best_of_both"]:
        for alg in ["GA","MA"]:
            elite = ELITE_FRACTION if method=="elitist" else 0
            settings.append(("survivor_method",method,alg,dict(survivor_method=method,elitism_rate=elite)))
    run_experiments("engine_experiments",settings)
