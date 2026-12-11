from experiments.experiment_runner import run_experiments

if __name__ == "__main__":
    settings = []
    for alg in ["GA","MA"]:
        for method in ["tournament","rank"]:
            settings.append(("selection_method",method,alg,dict(selection_method=method)))
        for size in [2,3,5]:
            settings.append(("tournament_size",size,alg,dict(tournament_size=size)))
    run_experiments("selection_experiments",settings)
