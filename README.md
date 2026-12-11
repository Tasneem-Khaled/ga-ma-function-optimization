## Function Optimization using Genetic and Memetic Algorithms

`AI310 / CS361` · `Project 27` · `Fall 2026`

Evolution Lab compares a Genetic Algorithm (GA) with a Memetic Algorithm (MA) on six continuous benchmark functions. Both algorithms share the same evolutionary engine; MA extends the GA with local search to refine selected offspring. The project investigates solution quality, convergence, computational cost, and the influence of evolutionary parameters under a common function-evaluation budget.

## Overview

- Real-valued chromosome encoding and minimization of the objective function.
- Random and hybrid population initialization.
- Tournament and rank-based parent selection.
- Single-point, two-point, arithmetic, and uniform crossover.
- Gaussian, uniform, and boundary mutation.
- Generational, elitist, and best-of-parents-and-offspring survivor selection.
- Coordinate and diagonal local search for MA.
- Reproducible, seed-based experiments, statistical summaries, and convergence plots.
- An interactive Streamlit dashboard with Plotly charts and CSV/JSON export.

## Benchmark functions

Each individual is a vector of real-valued decision variables. The default problem dimension is 2, and a lower objective value indicates a better solution.

| Function | Search bounds (per variable) | Reference solution | Reference minimum |
|---|---|---|---:|
| Sphere | [-5.12, 5.12] | All zeros | 0 |
| Rosenbrock | [-5, 10] | All ones | 0 |
| Rastrigin | [-5.12, 5.12] | All zeros | 0 |
| Ackley | [-5, 10] | All zeros | 0 |
| Griewank | [-600, 600] | All zeros | 0 |
| Schwefel | [-500, 500] | All variables ≈ 420.968746 | ≈ 0 |

Floating-point arithmetic can produce tiny deviations from the theoretical reference minimum.

## Algorithm workflow

```mermaid
flowchart TD
    A[Initialize population] --> B[Evaluate fitness]
    B --> C{Budget permits next generation?}
    C -- Yes --> D[Parent selection]
    D --> E[Crossover]
    E --> F[Mutation]
    F --> G{Memetic Algorithm?}
    G -- Yes --> H[Local search on selected offspring]
    G -- No --> I[Evaluate offspring and apply survivor selection]
    H --> I
    I --> J[Update best solution and history]
    J --> C
    C -- No --> K[Return results]
```

The default survivor strategy retains elites and fills the remaining population slots with offspring. GA skips local search; MA applies it to a configurable fraction of offspring. The engine records best-so-far fitness, cumulative objective evaluations, and execution time.

## Project structure

```text
ga-ma-function-optimization/
├── benchmarks/                 # Six objective functions and reference solutions
├── experiments/
│   ├── population_experiment.py
│   ├── selection_experiments.py
│   ├── genetic_operators_experiments.py
│   ├── local_search_experiments.py
│   ├── engine_experiments.py
│   └── experiment_runner.py     # Shared runner and result export
├── gui/
│   ├── app.py                   # Streamlit dashboard
│   ├── experiment.py            # Interface-to-engine adapter
│   └── run_gui.bat              # Windows launcher
├── .streamlit/config.toml       # Dashboard theme
├── tests/                      # Automated tests and manual test scripts
├── results/                    # Experiment data and plots
├── config.py                   # Baseline configuration
├── population.py               # Population initialization
├── selection.py                # Parent selection
├── operators.py                # Arithmetic crossover and Gaussian mutation
├── local_search.py             # Local refinement methods
├── engine.py                   # Shared GA/MA engine and survivor selection
├── visualization.py            # Statistical summaries and plots
├── main.py                     # Baseline comparison
├── requirements.txt
└── README.md
```

Additional crossover and mutation implementations currently reside in `tests/operators_experiments.py`, which the engine imports. Keep this file and `tests/__init__.py` in the project.

## Getting started

**Requirements:** Python 3.10 or later, pip, and a web browser. The project uses NumPy, pandas, Matplotlib, SciPy, pytest, Streamlit, and Plotly.

Open a terminal in the repository root. Use the project's Python interpreter (for example, the virtual environment configured in PyCharm).

```bash
python -m pip install -r requirements.txt
```

### 1. Validate the implementation

```bash
python -m tests.test_engine
python -m pytest -q tests/test_engine.py tests/test_operators.py tests/test_local_search.py tests/test_initial_population.py tests/test_population.py tests/test_rastrigin.py tests/test_sphere.py
```

These commands run the engine integration checks and the named automated test modules. Other scripts in `tests/` are manual demonstrations; some print results or write files when executed.

### 2. Launch the interactive dashboard

```bash
python -m streamlit run gui/app.py
```

Open **http://localhost:8501** if the browser does not open automatically. On Windows, `gui/run_gui.bat` provides an alternative launcher.

1. Select a benchmark function or all six functions.
2. Choose GA, MA, or both algorithms and select a single seed or ten seeds.
3. Configure the population, dimensions, evaluation budget, and evolutionary operators in the sidebar.
4. Click **Run experiment**.
5. Inspect convergence, separate generation plots, fitness distributions, and the comparison table.
6. Export the completed runs as CSV or JSON.

The dashboard calls the same optimization engine as the baseline and experiment scripts. It does not use precomputed or simulated results.

### 3. Run the baseline comparison

```bash
python main.py
```

The baseline compares GA and MA across all six benchmarks and ten seeds (120 runs). Matplotlib displays the plots; close each plot window to continue if execution is waiting. The baseline exports `results/results.csv` and `results/results.json` after visualization.

## Default configuration

The baseline settings are defined in `config.py`.

| Parameter | Default |
|---|---:|
| Dimensions | 2 |
| Population size | 50 |
| Seeds | 1–10 |
| Maximum function evaluations | 10,000 per run |
| Initialization | Random |
| Parent selection | Tournament |
| Tournament size | 2 |
| Crossover | Single-point |
| Crossover rate | 0.90 |
| Mutation | Gaussian |
| Mutation rate | 0.10 |
| Gaussian sigma | 5% of search range |
| Survivor selection | Elitist |
| Elitism rate | 0.10 |
| MA local-search method | Coordinate |
| MA local-search rate | 0.20 |
| Local-search step size | 1% of search range |
| Maximum local-search iterations | 3 |

Two-point crossover requires at least three dimensions. The crossover-method experiment uses five dimensions for all four methods, while the main baseline remains two-dimensional. Elitism rate applies to elitist survivor selection.

## Experimental evaluation

The experiments vary selected parameters while keeping the other settings fixed within each comparison. GA and MA use matched seeds and starting populations for corresponding configurations. Population-size and initialization experiments intentionally vary their respective factors.

### Smoke tests

The following reduced experiments use Sphere, one seed, and a smaller budget. Their outputs are written to separate `quick_test/` subfolders.

```bash
python -m experiments.engine_experiments --quick
python -m experiments.selection_experiments --quick
python -m experiments.genetic_operators_experiments --quick
```

### Full experiments

| Experiment | Factors studied | Planned runs |
|---|---|---:|
| Population | Population size; random vs hybrid initialization | 720 |
| Parent selection | Tournament vs rank; tournament size | 600 |
| Genetic operators | Crossover and mutation methods and rates | 1,560 |
| Local search | GA vs MA variants; method, step size, iterations | 480 |
| Engine | Elitism rate, survivor selection, local-search rate | 1,140 |

The run counts describe the configured experiments, not a claim that all experiments have already been completed. Some baseline configurations are repeated across experiment groups. The local-search runner also includes a separate dimension check.

```bash
python -m experiments.population_experiment
python -m experiments.selection_experiments
python -m experiments.genetic_operators_experiments
python -m experiments.local_search_experiments
python -m experiments.engine_experiments
```

**Back up existing results before running full experiments.** The scripts overwrite their corresponding output files. Do not use `--quick` output as final experimental evidence.

### Results and reproducibility

| Run group | Output location |
|---|---|
| Baseline | `results/results.csv`, `results/results.json` |
| Population | `results/population_*.csv`, `results/population_experiments.json` |
| Parent selection | `results/selection_experiments/` |
| Genetic operators | `results/genetic_operators_experiments/` |
| Local search | `results/experiments/` |
| Engine | `results/engine_experiments/` |

The shared experiment runner exports raw CSV, raw JSON, and summary CSV files. The population and local-search runners also export their own analysis files.

Evaluation metrics include best, mean, and median fitness, sample standard deviation, execution time, evaluation count, generation count, and convergence history where recorded. Comparisons use objective evaluations rather than generation count alone because local refinement incurs additional objective calls.

- The evaluation budget is an upper bound; conservative generation-cost checks may leave unused evaluations.
- Hybrid initialization includes the cost of evaluating its candidate pool in the evaluation count.
- Engine execution time excludes population initialization; the GUI separately records initialization time.
- Convergence uses best-so-far fitness. Shared-budget plots align recorded histories stepwise; separate generation plots show each algorithm's progress.
- Log plots may display a small positive floor for values near zero; raw results retain their original values.
- Conclusions should be limited to the tested functions, configurations, and seeds.

## Technologies

| Tool | Purpose |
|---|---|
| Python | Optimization algorithms and experimental workflow |
| NumPy & pandas | Numerical operations and analysis |
| Matplotlib & Plotly | Static and interactive visualizations |
| SciPy | Statistical analysis |
| Streamlit | Interactive web dashboard |
| pytest | Automated testing |
| Git & GitHub | Version control and team collaboration |

---

**Faculty of Computers and Artificial Intelligence · Helwan University**  
Artificial Intelligence — Fall 2026
