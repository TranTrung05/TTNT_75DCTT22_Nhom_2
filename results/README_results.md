# Experimental results

## Configuration

- Dimension: D = 30
- Population: N = 30
- Maximum iterations: T = 500
- Independent runs: 30
- Seeds: 42 through 71, shared by PSO and WOA for paired comparisons
- Benchmark functions: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel
- PSO uses the existing comparison setup `v_max = 0.1 * (ub - lb)`; WOA uses `b = 1`.
- Each algorithm call receives its seed directly. The implementations use their own
  `numpy.random.default_rng(seed)`, so `numpy.random.seed()` alone does not seed them.

## Files

| File | Meaning |
|---|---|
| `raw/all_runs.csv` | One row per run: function, algorithm, run, seed, best fitness, and elapsed seconds |
| `tables/summary_by_func.csv` | Best, mean, sample standard deviation, median fitness, and mean runtime by function and algorithm |
| `tables/wilcoxon_input.csv` | Paired PSO/WOA fitness values for each function and run, ready for Wilcoxon signed-rank testing |
| `tables/convergence_mean.csv` | Mean best-so-far fitness at each iteration across the 30 runs |
| `figures/convergence_<Function>.png` | Mean convergence of PSO and WOA with the 25–75% interquartile band; logarithmic y-axis (symlog when values reach exactly 0) |
| `figures/boxplot_all.png` | 2×3 comparison of the run-level best fitness distributions; logarithmic y-axes (symlog when values reach exactly 0) |
| `README_results.md` | This configuration and file guide |

## Re-running

From the repository root, run:

```bash
python experiments/run_all.py
```
