# ga-ma-function-optimization
AI Project 27: Comparing GA and MA on benchmark functions

## Setup
Python 3.10+ (with Tkinter for the desktop interface). From the repository root:

```bash
python -m pip install -r requirements.txt
python -m tests.test_engine_upgrade
python -m pytest -q tests/test_operators.py
python gui/app.py
```

The GUI calls the existing engine. Choose a benchmark, GA/MA/Both, initialization,
seed(s) and parameters. Click Run experiment. Results and convergence plots appear
in the interface; export saves CSV and JSON including the chosen parameters.
Two-point crossover requires at least three dimensions. The baseline remains 2D.
Elitism rate applies only to elitist survivor selection. Execution time excludes
initialization; the GUI export also records initialization time separately.

## Baseline and experiments
The original `main.py`, `config.py` and `population.py` are unchanged.

```bash
python main.py
python -m experiments.engine_experiments --quick
python -m experiments.selection_experiments --quick
python -m experiments.genetic_operators_experiments --quick
```

Remove `--quick` for the full six benchmarks and ten seeds. Quick results go in
separate `quick_test` folders. Full runs write `raw_runs.csv`, `raw_runs.json`
and `summary.csv` in the corresponding results folder. Existing full-run files
with these names will be overwritten, so back up any previous results first.

- Engine: 1,140 runs (elitism rate, local-search rate, survivor method).
- Selection: 600 runs (parent method and tournament size).
- Operators: 1,560 runs (crossover/mutation methods and rates). Crossover-method
  comparison uses five dimensions for every method. Other experiments use config.
- Population: `python -m experiments.population_experiment` (720 runs; overwrites its
  previous results). The initial-best value now uses the engine history, without
  redundant objective calls.
- Local search: `python -m experiments.local_search_experiments` (Hager's submitted runner, imported
  from her archive, with the diagonal-search import updated). It writes to
  `results/experiments/`. Back up existing results before rerunning.

The budget is an upper bound, not a guarantee that every run uses exactly that
many evaluations. Methods are compared with the same seeds and starting populations
within each fixed dimension/function configuration. The results are not yet evidence
of a universally optimal configuration.
