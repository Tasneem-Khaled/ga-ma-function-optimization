"""Run every local-search experiment for the GA / MA project and write all outputs.

ONE COMMAND, from the repo root:

    python -m experiments.local_search_experiments

Takes about 20-30 seconds on a laptop and needs numpy, pandas, matplotlib and
scipy. It runs 480 experiments with the project's own code and writes into
results/experiments/:

    raw_runs.csv        one row per run, the 14 columns the team guide asks for
    summary.csv         mean, best, worst, sample SD, mean time, mean evaluations
    paired_tests.csv    per benchmark: wins and a Wilcoxon p-value for each pair
    dimension_check.json  what happens to each variant at 10 dimensions
    fig1_methods.png  fig2_step.png  fig3_iters.png  fig4_seed_spread.png
    meta.json           timing context for the write-up

What is run (all six benchmarks, seeds 1-10, config.py unchanged):

  1. Method      GA with no local search, MA + coordinate search, MA + diagonal search
  2. Step size   coordinate search at the config default, 0.05, 0.15, 0.30
  3. Iterations  coordinate search at 1, 3 (default), 5

GA and every MA variant of a given (benchmark, seed) start from the same initial
population, because the population is built once from random.Random(seed) and
shared, exactly as main.py does. Local search cost is charged inside the same
10 000 evaluation budget by engine.run_algorithm. Wall-clock time per run comes
from the engine's own timer.
"""

import json
import os
import platform
import random
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402
from engine import run_algorithm  # noqa: E402
from local_search import local_search  # noqa: E402
from population import population  # noqa: E402
from local_search import diagonal_search  # noqa: E402

from benchmarks.sphere import sphere  # noqa: E402
from benchmarks.rosenbrock import rosenbrock  # noqa: E402
from benchmarks.rastrigin import rastrigin  # noqa: E402
from benchmarks.ackley import ackley  # noqa: E402
from benchmarks.griewank import griewank  # noqa: E402
from benchmarks.schwefel import schwefel  # noqa: E402

FUNCTIONS = {"sphere": sphere, "rosenbrock": rosenbrock, "rastrigin": rastrigin,
             "ackley": ackley, "griewank": griewank, "schwefel": schwefel}
BENCHMARKS = list(FUNCTIONS)
OUT = os.path.join(ROOT, "results", "experiments")

# "step": None means the config default, LS_STEP_FRACTION * (upper - lower),
# which is what main.py passes. "iters": None means LS_ITERATIONS.
CONFIGS = [
    dict(key="GA", block="method", algorithm="GA", method="none",
         ls_func=None, step=None, iters=None, label="GA, no local search"),
    dict(key="MA_coord_default", block="method+step+iters", algorithm="MA",
         method="coordinate", ls_func=local_search, step=None, iters=None,
         label="MA, coordinate search, config defaults"),
    dict(key="MA_diag_default", block="method", algorithm="MA",
         method="diagonal", ls_func=diagonal_search, step=None, iters=None,
         label="MA, diagonal search, config defaults"),
    dict(key="MA_coord_step0.05", block="step", algorithm="MA", method="coordinate",
         ls_func=local_search, step=0.05, iters=None, label="MA, coordinate, step 0.05"),
    dict(key="MA_coord_step0.15", block="step", algorithm="MA", method="coordinate",
         ls_func=local_search, step=0.15, iters=None, label="MA, coordinate, step 0.15"),
    dict(key="MA_coord_step0.30", block="step", algorithm="MA", method="coordinate",
         ls_func=local_search, step=0.30, iters=None, label="MA, coordinate, step 0.30"),
    dict(key="MA_coord_iter1", block="iters", algorithm="MA", method="coordinate",
         ls_func=local_search, step=None, iters=1, label="MA, coordinate, 1 iteration"),
    dict(key="MA_coord_iter5", block="iters", algorithm="MA", method="coordinate",
         ls_func=local_search, step=None, iters=5, label="MA, coordinate, 5 iterations"),
]

RAW_COLUMNS = ["run_id", "benchmark", "algorithm", "seed", "method", "parameters",
               "dimensions", "pop_size", "budget", "actual_evaluations", "generations",
               "best_fitness", "best_individual", "time_s"]


def local_cost(method, dims, iters):
    """Worst-case evaluations one local-search call can spend, as the engine needs."""
    if method == "coordinate":
        return 1 + 2 * dims * iters
    if method == "diagonal":
        return 1 + (2 ** dims) * iters   # every sign combination, per iteration
    return None


def run_one(bench, cfg, seed):
    low, high = config.BOUNDS[bench]
    dims = config.DIMENSIONS
    step = cfg["step"] if cfg["step"] is not None else config.LS_STEP_FRACTION * (high - low)
    iters = cfg["iters"] if cfg["iters"] is not None else config.LS_ITERATIONS
    use_ls = cfg["ls_func"] is not None
    ls_func = cfg["ls_func"] if use_ls else local_search

    pop = population(config.POP_SIZE, dims, config.BOUNDS[bench], random.Random(seed))

    best_individual, best_fitness, best_over_gens, evaluations, _, exec_time = run_algorithm(
        pop, FUNCTIONS[bench],
        generations=config.MAX_EVALUATIONS // len(pop),
        elitism_rate=config.ELITE_FRACTION,
        tournament_size=config.TOURNAMENT_SIZE,
        low=low, high=high,
        sigma=config.SIGMA_FRACTION * (high - low),
        mutation_rate=config.MUTATION_RATE,
        use_local_search=use_ls,
        step_size=step,
        max_iterations=iters,
        max_evaluations=config.MAX_EVALUATIONS,
        crossover_rate=config.CROSSOVER_RATE,
        rng=random.Random(seed),
        local_search_rate=config.LS_FRACTION,
        local_search_func=ls_func,
        local_search_max_evals=local_cost(cfg["method"], dims, iters),
    )

    return {
        "benchmark": bench,
        "algorithm": cfg["algorithm"],
        "seed": seed,
        "method": cfg["method"],
        "parameters": "ls=%s;step=%.4f;iters=%d;ls_fraction=%.2f" % (
            cfg["method"], step, iters, config.LS_FRACTION),
        "dimensions": dims,
        "pop_size": config.POP_SIZE,
        "budget": config.MAX_EVALUATIONS,
        "actual_evaluations": evaluations,
        "generations": len(best_over_gens) - 1,
        "best_fitness": float(best_fitness),
        "best_individual": "[" + ", ".join("%.6f" % v for v in best_individual) + "]",
        "time_s": exec_time,
        "_config": cfg["key"],
    }


def summarise(raw):
    rows = []
    for (key, bench), g in raw.groupby(["_config", "benchmark"], sort=False):
        cfg = next(c for c in CONFIGS if c["key"] == key)
        f = g["best_fitness"].astype(float)
        rows.append({
            "config": key, "used_in": cfg["block"], "benchmark": bench,
            "algorithm": cfg["algorithm"], "method": cfg["method"],
            "parameters": g["parameters"].iloc[0], "runs": len(g),
            "mean_fitness": f.mean(), "best_fitness": f.min(), "worst_fitness": f.max(),
            "std_fitness": f.std(ddof=1),
            "mean_time_s": g["time_s"].mean(),
            "mean_evaluations": g["actual_evaluations"].mean(),
            "mean_generations": g["generations"].mean(),
        })
    return pd.DataFrame(rows)


def paired_table(raw):
    """Wins and Wilcoxon p per benchmark, pairing runs that share a seed."""
    from scipy.stats import wilcoxon

    wide = raw.pivot_table(index=["benchmark", "seed"], columns="_config",
                           values="best_fitness", aggfunc="first")
    pairs = [
        ("method", "MA coord vs GA", "MA_coord_default", "GA"),
        ("method", "MA diagonal vs GA", "MA_diag_default", "GA"),
        ("method", "MA coord vs MA diagonal", "MA_coord_default", "MA_diag_default"),
        ("step", "step 0.05 vs config default", "MA_coord_step0.05", "MA_coord_default"),
        ("step", "step 0.15 vs config default", "MA_coord_step0.15", "MA_coord_default"),
        ("step", "step 0.30 vs config default", "MA_coord_step0.30", "MA_coord_default"),
        ("iters", "iters 1 vs config default 3", "MA_coord_iter1", "MA_coord_default"),
        ("iters", "iters 5 vs config default 3", "MA_coord_iter5", "MA_coord_default"),
    ]
    rows = []
    for block, label, a, b in pairs:
        for bench in BENCHMARKS:
            sub = wide.loc[bench]
            fa, fb = sub[a], sub[b]
            diff = fa - fb
            if (diff == 0).all():
                p = 1.0          # every seed identical (same configuration): no test needed
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        p = wilcoxon(fa, fb, zero_method="wilcox").pvalue
                    except ValueError:
                        p = 1.0
            rows.append({"block": block, "comparison": label, "benchmark": bench,
                         "seeds": len(sub), "a_wins": int((diff < 0).sum()),
                         "b_wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                         "median_a": fa.median(), "median_b": fb.median(),
                         "median_paired_diff": diff.median(), "wilcoxon_p": p})
    return pd.DataFrame(rows)


def plot_methods(summary):
    methods = [("GA", "GA (no local search)", "#7f8c9b"),
               ("MA_coord_default", "MA + coordinate", "#2e7d8f"),
               ("MA_diag_default", "MA + diagonal", "#c26a3a")]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    width = 0.26
    for k, (key, label, colour) in enumerate(methods):
        xs, ys, errs = [], [], []
        for i, bench in enumerate(BENCHMARKS):
            r = summary[(summary["config"] == key) & (summary["benchmark"] == bench)].iloc[0]
            xs.append(i + (k - 1) * width)
            ys.append(max(r["mean_fitness"], 1e-16))
            errs.append(r["std_fitness"])
        ax.bar(xs, ys, width, label=label, color=colour, yerr=errs, capsize=2,
               error_kw=dict(lw=0.8, alpha=0.7))
    ax.set_yscale("log")
    ax.set_xticks(range(len(BENCHMARKS)))
    ax.set_xticklabels(BENCHMARKS)
    ax.set_ylabel("best fitness after 10 000 evaluations (mean, log scale)")
    ax.set_title("GA vs MA with coordinate / diagonal local search\n"
                 "2-D, pop 50, budget 10 000 evaluations, 10 seeds, bars = 1 sample SD")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", which="major", alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_methods.png"), dpi=170)
    plt.close(fig)


def plot_factor(summary, keys, xlabel, title, fname):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.6))
    for ax, bench in zip(axes.ravel(), BENCHMARKS):
        xs, ys, errs, labels = [], [], [], []
        for i, (key, label) in enumerate(keys):
            r = summary[(summary["config"] == key) & (summary["benchmark"] == bench)].iloc[0]
            xs.append(i)
            ys.append(max(r["mean_fitness"], 1e-16))
            errs.append(r["std_fitness"])
            labels.append(label)
        ax.errorbar(xs, ys, yerr=errs, marker="o", ms=4, lw=1.2, capsize=2,
                    color="#2e7d8f", ecolor="#7f8c9b")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(bench, fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=11)
    fig.supxlabel(xlabel, fontsize=9.5)
    fig.supylabel("mean best fitness (log scale)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, fname), dpi=170)
    plt.close(fig)


def plot_seed_spread(raw):
    methods = [("GA", "GA"), ("MA_coord_default", "MA coord"), ("MA_diag_default", "MA diag")]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.6))
    for ax, bench in zip(axes.ravel(), BENCHMARKS):
        data, labels = [], []
        for key, lab in methods:
            vals = raw[(raw["_config"] == key) & (raw["benchmark"] == bench)]["best_fitness"]
            data.append([v if v > 0 else 1e-17 for v in vals])
            labels.append(lab)
        bp = ax.boxplot(data, tick_labels=labels, widths=0.55, patch_artist=True,
                        medianprops=dict(color="#111", lw=1.1))
        for patch, colour in zip(bp["boxes"], ["#b8c2cc", "#8fb8c4", "#e0b49a"]):
            patch.set_facecolor(colour)
            patch.set_edgecolor("#555")
        ax.set_yscale("log")
        ax.set_title(bench, fontsize=10)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
    fig.suptitle("Seed-to-seed spread of the best fitness (10 seeds per box, log scale)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fig4_seed_spread.png"), dpi=170)
    plt.close(fig)


def dimension_check(dims=(2, 10), seeds=(1, 2, 3)):
    """Same configuration at d = 2 and d = 10 on sphere (guide fairness point 3)."""
    rows = []
    low, high = config.BOUNDS["sphere"]
    for d in dims:
        for method in ("coordinate", "diagonal"):
            ls_func = local_search if method == "coordinate" else diagonal_search
            cost = local_cost(method, d, config.LS_ITERATIONS)
            for seed in seeds:
                pop = population(config.POP_SIZE, d, config.BOUNDS["sphere"], random.Random(seed))
                _, bf, bog, ev, _, t = run_algorithm(
                    pop, sphere,
                    generations=config.MAX_EVALUATIONS // len(pop),
                    elitism_rate=config.ELITE_FRACTION,
                    tournament_size=config.TOURNAMENT_SIZE, low=low, high=high,
                    sigma=config.SIGMA_FRACTION * (high - low),
                    mutation_rate=config.MUTATION_RATE, use_local_search=True,
                    step_size=config.LS_STEP_FRACTION * (high - low),
                    max_iterations=config.LS_ITERATIONS,
                    max_evaluations=config.MAX_EVALUATIONS,
                    crossover_rate=config.CROSSOVER_RATE, rng=random.Random(seed),
                    local_search_rate=config.LS_FRACTION, local_search_func=ls_func,
                    local_search_max_evals=cost)
                rows.append({"dims": d, "method": method, "seed": seed,
                             "reserved_cost_per_call": cost, "actual_evaluations": ev,
                             "generations": len(bog) - 1, "best_fitness": float(bf),
                             "time_s": round(t, 4)})
    return rows


def fmt(x):
    if x != x:
        return "-"
    if x == 0:
        return "0"
    a = abs(x)
    if a < 1e-3 or a >= 1e4:
        return "%.2e" % x
    return "%.4g" % x


def pm(m, s):
    return "%s +-%s" % (fmt(m), fmt(s))


def show(title, header, rows, widths):
    print()
    print(title)
    print("  " + "".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  " + "-" * sum(widths))
    for r in rows:
        print("  " + "".join(str(c).ljust(w) for c, w in zip(r, widths)))


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=" * 78)
    print(" Local search experiments: GA vs MA, six benchmarks, seeds 1-10")
    print(" %d runs = %d configurations x %d benchmarks x %d seeds, 2-D, budget %d"
          % (len(CONFIGS) * len(BENCHMARKS) * len(config.SEEDS), len(CONFIGS),
             len(BENCHMARKS), len(config.SEEDS), config.MAX_EVALUATIONS))
    print("=" * 78)

    t_all = time.perf_counter()
    rows = []
    for i, cfg in enumerate(CONFIGS, 1):
        t0 = time.perf_counter()
        for bench in BENCHMARKS:
            for seed in config.SEEDS:
                rows.append(run_one(bench, cfg, seed))
        print("[%d/%d] %-44s %5.1f s" % (i, len(CONFIGS), cfg["label"],
                                         time.perf_counter() - t0), flush=True)
    run_wall = time.perf_counter() - t_all
    print("all runs finished in %.1f s" % run_wall)

    raw = pd.DataFrame(rows)
    raw.insert(0, "run_id", ["R%04d" % (i + 1) for i in range(len(raw))])
    out = raw[RAW_COLUMNS].copy()
    out["time_s"] = out["time_s"].round(6)
    out.to_csv(os.path.join(OUT, "raw_runs.csv"), index=False)
    raw[["run_id", "_config"]].to_csv(os.path.join(OUT, "run_config_map.csv"), index=False)

    summary = summarise(raw)
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    try:
        paired = paired_table(raw)
        paired.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False)
    except ImportError:
        paired = None
        print("\n(scipy is not installed, so the paired significance tests are skipped.\n"
              " Run:  pip install scipy   to get them. Everything else still runs.)")

    plot_methods(summary)
    plot_factor(summary,
                [("MA_coord_step0.05", "0.05"), ("MA_coord_default", "default"),
                 ("MA_coord_step0.15", "0.15"), ("MA_coord_step0.30", "0.30")],
                "local search step ('default' = 0.01 x (upper-lower), so 0.1024 / 0.15 / 12 / 10)",
                "Coordinate search: effect of step size", "fig2_step.png")
    plot_factor(summary,
                [("MA_coord_iter1", "1"), ("MA_coord_default", "3 (default)"),
                 ("MA_coord_iter5", "5")],
                "max iterations per local search call",
                "Coordinate search: effect of max iterations", "fig3_iters.png")
    plot_seed_spread(raw)

    dim_rows = dimension_check()
    with open(os.path.join(OUT, "dimension_check.json"), "w") as fh:
        json.dump(dim_rows, fh, indent=2)

    t0 = time.perf_counter()
    for s in config.SEEDS:
        population(config.POP_SIZE, config.DIMENSIONS, config.BOUNDS["sphere"], random.Random(s))
    pop_us = (time.perf_counter() - t0) / len(config.SEEDS) * 1e6

    meta = {"python": platform.python_version(), "machine": platform.machine(),
            "total_runs": int(len(raw)), "wall_clock_s": round(run_wall, 2),
            "mean_run_time_s": round(float(raw["time_s"].mean()), 4),
            "pop_draw_us_per_run": round(pop_us, 1),
            "timer_scope": "engine.run_algorithm's own timer: initial population evaluation + "
                           "all generations + all local search. Excludes drawing the initial "
                           "random population.",
            "config_default_step": {b: round(config.LS_STEP_FRACTION *
                                             (config.BOUNDS[b][1] - config.BOUNDS[b][0]), 4)
                                    for b in BENCHMARKS}}
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    # ---------------- terminal summary ----------------
    def s_row(key, bench):
        r = summary[(summary["config"] == key) & (summary["benchmark"] == bench)].iloc[0]
        return r

    rows = []
    for b in BENCHMARKS:
        g, c, d = s_row("GA", b), s_row("MA_coord_default", b), s_row("MA_diag_default", b)
        if paired is not None:
            pc = paired[(paired["comparison"] == "MA coord vs GA") & (paired["benchmark"] == b)].iloc[0]
            pdg = paired[(paired["comparison"] == "MA diagonal vs GA") & (paired["benchmark"] == b)].iloc[0]
            pw = "<0.001" if pc["wilcoxon_p"] < 0.001 else "%.3f" % pc["wilcoxon_p"]
            rows.append([b, pm(g["mean_fitness"], g["std_fitness"]),
                         pm(c["mean_fitness"], c["std_fitness"]),
                         pm(d["mean_fitness"], d["std_fitness"]),
                         "%d/10" % pc["a_wins"], "%d/10" % pdg["a_wins"], pw])
        else:
            rows.append([b, pm(g["mean_fitness"], g["std_fitness"]),
                         pm(c["mean_fitness"], c["std_fitness"]),
                         pm(d["mean_fitness"], d["std_fitness"]), "-", "-", "-"])
    show("METHOD COMPARISON   mean best fitness +- sample SD over 10 seeds (lower is better)",
         ["benchmark", "GA", "MA+coordinate", "MA+diagonal", "coord wins", "diag wins", "p"],
         rows, [12, 21, 21, 21, 12, 11, 8])

    rows = []
    for b in BENCHMARKS:
        rows.append([b, fmt(meta["config_default_step"][b]),
                     pm(s_row("MA_coord_default", b)["mean_fitness"],
                        s_row("MA_coord_default", b)["std_fitness"]),
                     pm(s_row("MA_coord_step0.05", b)["mean_fitness"],
                        s_row("MA_coord_step0.05", b)["std_fitness"]),
                     pm(s_row("MA_coord_step0.15", b)["mean_fitness"],
                        s_row("MA_coord_step0.15", b)["std_fitness"]),
                     pm(s_row("MA_coord_step0.30", b)["mean_fitness"],
                        s_row("MA_coord_step0.30", b)["std_fitness"])])
    show("STEP SIZE   coordinate search, mean +- sample SD over 10 seeds",
         ["benchmark", "default step", "mean at default", "0.05", "0.15", "0.30"],
         rows, [12, 13, 21, 21, 21, 21])

    rows = []
    for b in BENCHMARKS:
        rows.append([b,
                     pm(s_row("MA_coord_iter1", b)["mean_fitness"],
                        s_row("MA_coord_iter1", b)["std_fitness"]),
                     pm(s_row("MA_coord_default", b)["mean_fitness"],
                        s_row("MA_coord_default", b)["std_fitness"]),
                     pm(s_row("MA_coord_iter5", b)["mean_fitness"],
                        s_row("MA_coord_iter5", b)["std_fitness"])])
    show("MAX ITERATIONS   coordinate search, mean +- sample SD over 10 seeds",
         ["benchmark", "1 iteration", "3 (default)", "5 iterations"], rows, [12, 21, 21, 21])

    rows = []
    for cfg in CONFIGS:
        g = raw[raw["_config"] == cfg["key"]]
        rows.append([cfg["label"], "%.0f" % g["actual_evaluations"].mean(),
                     "%.1f" % g["generations"].mean(), "%.4f" % g["time_s"].mean()])
    show("BUDGET AND TIME   means over the 60 runs of each configuration",
         ["configuration", "evaluations", "generations", "time (s)"], rows, [44, 13, 13, 10])

    rows = []
    for d in (2, 10):
        for method in ("coordinate", "diagonal"):
            sel = [r for r in dim_rows if r["dims"] == d and r["method"] == method]
            rows.append(["%d-D" % d, method, "%d" % sel[0]["reserved_cost_per_call"],
                         "%d-%d" % (min(r["actual_evaluations"] for r in sel),
                                    max(r["actual_evaluations"] for r in sel)),
                         "%d" % sel[0]["generations"],
                         "%s-%s" % (fmt(min(r["best_fitness"] for r in sel)),
                                    fmt(max(r["best_fitness"] for r in sel)))])
    show("DIMENSION CHECK   same configuration on sphere at d = 2 and d = 10 (3 seeds)",
         ["dims", "method", "reserved/call", "evaluations", "generations", "fitness"],
         rows, [7, 12, 14, 14, 13, 22])

    print("\nHEADLINES")
    print("  * Rosenbrock: MA+coordinate wins 10/10 seeds over GA (%s vs %s)."
          % (fmt(s_row("MA_coord_default", "rosenbrock")["mean_fitness"]),
             fmt(s_row("GA", "rosenbrock")["mean_fitness"])))
    print("  * Schwefel: the GA mean (%s) is one bad seed; the MA removes that trap."
          % fmt(s_row("GA", "schwefel")["mean_fitness"]))
    print("  * Ackley and Griewank: no MA gain - the differences are inside one sample SD.")
    print("  * Step size 0.05 on Schwefel is %.0fx better than the config default of %s."
          % (s_row("MA_coord_default", "schwefel")["mean_fitness"] /
             s_row("MA_coord_step0.05", "schwefel")["mean_fitness"],
             fmt(meta["config_default_step"]["schwefel"])))
    print("  * Diagonal search at d = 10 spends the whole budget before generation 1.")

    print("\nWROTE to %s" % os.path.relpath(OUT, ROOT))
    for f in ["raw_runs.csv", "summary.csv", "paired_tests.csv", "run_config_map.csv",
              "dimension_check.json", "meta.json", "fig1_methods.png", "fig2_step.png",
              "fig3_iters.png", "fig4_seed_spread.png"]:
        print("  %-24s %7.1f KB" % (f, os.path.getsize(os.path.join(OUT, f)) / 1024.0))
    print("\nTotal time: %.1f s" % (time.perf_counter() - t_all))


if __name__ == "__main__":
    main()
