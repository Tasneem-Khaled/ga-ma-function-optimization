from experiments.experiment_runner import run_experiments

if __name__ == "__main__":
    settings = []
    for alg in ["GA","MA"]:
        # d=5 for every crossover method, so two internal cuts are possible.
        for method in ["single_point","two_point","arithmetic","uniform"]:
            settings.append(("crossover_method",method,alg,dict(crossover_method=method,dimensions=5)))
        for method in ["gaussian","uniform","boundary"]:
            settings.append(("mutation_method",method,alg,dict(mutation_method=method)))
        for rate in [.7,.9,1.0]:
            settings.append(("crossover_rate",rate,alg,dict(crossover_rate=rate)))
        for rate in [.05,.1,.2]:
            settings.append(("mutation_rate",rate,alg,dict(mutation_rate=rate)))
    run_experiments("genetic_operators_experiments",settings)
