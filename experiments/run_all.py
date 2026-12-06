"""Run the paired PSO/WOA benchmark experiment and export report-ready outputs."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.benchmarks import get_benchmark
from src.pso import pso
from src.woa import woa

DIM = 30
POPULATION = 30
MAX_ITER = 500
N_RUNS = 30
BASE_SEED = 42
SEEDS = range(BASE_SEED, BASE_SEED + N_RUNS)
VMAX_RATIO = 0.1
FUNCTIONS = [
    ("Sphere", "sphere"),
    ("Rosenbrock", "rosenbrock"),
    ("Rastrigin", "rastrigin"),
    ("Ackley", "ackley"),
    ("Griewank", "griewank"),
    ("Schwefel", "schwefel"),
]
ALGORITHMS = ("PSO", "WOA")


def _write_results_readme(path: Path) -> None:
    content = """# Experimental results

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
"""
    path.write_text(content, encoding="utf-8")


def _set_log_scale(ax, values) -> None:
    """Trục y thang log; nếu dữ liệu có giá trị 0 thì dùng symlog.

    Trục log thuần không vẽ được giá trị 0 (ví dụ WOA đạt đúng 0 trên Rastrigin,
    Griewank): điểm bị bỏ hoặc phải ép về một số rất nhỏ làm méo trục. Symlog giữ
    một đoạn tuyến tính quanh 0 (ngưỡng = bậc của giá trị dương nhỏ nhất), phần còn
    lại vẫn là thang log, nên 0 hiển thị đúng ở đáy trục với nhãn "0".
    """
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    positive = v[v > 0]
    if positive.size == v.size:
        ax.set_yscale("log")
        return
    linthresh = 10.0 ** np.floor(np.log10(positive.min())) if positive.size else 1.0
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.6)
    # hạ đáy trục một chút để hộp / đường tại đúng 0 không bị đè lên trục x
    ax.set_ylim(bottom=-0.35 * linthresh)


def _plot_convergence(
    function: str,
    curves: dict[tuple[str, str], list[np.ndarray]],
    figures_dir: Path,
) -> None:
    iterations = np.arange(1, MAX_ITER + 1)
    fig, ax = plt.subplots(figsize=(8, 5))

    plotted = []
    for algorithm, color in (("PSO", "tab:blue"), ("WOA", "tab:orange")):
        values = np.asarray(curves[(function, algorithm)], dtype=float)
        mean = values.mean(axis=0)
        # Dải tứ phân vị 25–75% thay cho mean ± std: trên thang log, mean − std
        # thường âm (phân phối lệch) nên dải ± std luôn kéo xuống đáy, không có ý nghĩa.
        q25, q75 = np.percentile(values, [25, 75], axis=0)
        ax.plot(iterations, mean, label=f"{algorithm} (mean)", color=color)
        ax.fill_between(iterations, q25, q75, color=color, alpha=0.2,
                        label=f"{algorithm} (IQR 25–75%)")
        plotted.extend([mean, q25, q75])

    ax.set_title(f"{function} convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best fitness")
    _set_log_scale(ax, plotted)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / f"convergence_{function}.png", dpi=300)
    plt.close(fig)


def _plot_boxplots(raw: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (function, _) in zip(axes.flat, FUNCTIONS):
        function_rows = raw[raw["function"] == function]
        data = [
            function_rows.loc[function_rows["algorithm"] == algorithm, "best_f"].to_numpy()
            for algorithm in ALGORITHMS
        ]
        ax.boxplot(data, tick_labels=list(ALGORITHMS))
        ax.set_title(function)
        ax.set_ylabel("Best fitness")
        _set_log_scale(ax, np.concatenate(data))
        for pos, values in enumerate(data, start=1):
            if values.size and np.all(values == 0):
                ax.annotate(f"= 0 ở cả {values.size} lần chạy", xy=(pos, 0),
                            xytext=(0, 14), textcoords="offset points",
                            ha="center", fontsize=9, color="tab:orange")
        ax.grid(True, which="both", axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "boxplot_all.png", dpi=300)
    plt.close(fig)


def _print_checklist() -> None:
    files = [
        ("results/raw/all_runs.csv", "số liệu chạy thô; phụ lục / dữ liệu gốc"),
        ("results/tables/summary_by_func.csv", "bảng tổng hợp kết quả theo hàm"),
        ("results/tables/wilcoxon_input.csv", "dữ liệu ghép cặp để kiểm định Wilcoxon"),
        ("results/tables/convergence_mean.csv", "bảng số liệu hội tụ trung bình"),
    ]
    files.extend(
        (f"results/figures/convergence_{function}.png",
         f"đồ thị hội tụ {function} (mean + IQR 25–75%)")
        for function, _ in FUNCTIONS
    )
    files.extend([
        ("results/figures/boxplot_all.png", "boxplot so sánh sáu hàm"),
        ("results/README_results.md", "cấu hình và hướng dẫn tái lập"),
    ])

    print("\n=== Checklist file đầu ra → mục sử dụng ===")
    for filename, purpose in files:
        print(f"  {filename} -> {purpose}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    output_dir = ROOT_DIR / "results"
    raw_dir = output_dir / "raw"
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    for directory in (raw_dir, tables_dir, figures_dir):
        os.makedirs(directory, exist_ok=True)

    rows: list[dict[str, object]] = []
    curves: dict[tuple[str, str], list[np.ndarray]] = {}

    total_configs = len(FUNCTIONS) * len(ALGORITHMS)
    config_index = 0
    for function, benchmark_key in FUNCTIONS:
        benchmark = get_benchmark(benchmark_key)
        lb, ub = benchmark.bounds
        vmax = VMAX_RATIO * (ub - lb)

        for algorithm in ALGORITHMS:
            config_index += 1
            curves[(function, algorithm)] = []
            print(f"[{config_index}/{total_configs}] {function} / {algorithm}", flush=True)

            for run, seed in enumerate(SEEDS, start=1):
                start = time.perf_counter()
                if algorithm == "PSO":
                    _, best_f, curve = pso(
                        benchmark.func,
                        DIM,
                        benchmark.bounds,
                        N=POPULATION,
                        T=MAX_ITER,
                        seed=seed,
                        v_max=vmax,
                    )
                else:
                    _, best_f, curve = woa(
                        benchmark.func,
                        DIM,
                        benchmark.bounds,
                        N=POPULATION,
                        T=MAX_ITER,
                        seed=seed,
                        b=1.0,
                    )
                elapsed = time.perf_counter() - start

                curve_values = np.asarray(curve, dtype=float)
                if curve_values.shape != (MAX_ITER,):
                    raise ValueError(
                        f"{algorithm} on {function}, run {run} returned "
                        f"curve shape {curve_values.shape}; expected ({MAX_ITER},)"
                    )
                curves[(function, algorithm)].append(curve_values)
                rows.append({
                    "function": function,
                    "algorithm": algorithm,
                    "run": run,
                    "seed": seed,
                    "best_f": float(best_f),
                    "time_sec": elapsed,
                })

    raw = pd.DataFrame(
        rows,
        columns=["function", "algorithm", "run", "seed", "best_f", "time_sec"],
    )
    raw_path = raw_dir / "all_runs.csv"
    raw.to_csv(raw_path, index=False)

    summary = (
        raw.groupby(["function", "algorithm"], sort=False)
        .agg(
            best=("best_f", "min"),
            mean=("best_f", "mean"),
            std=("best_f", "std"),
            median=("best_f", "median"),
            time_mean=("time_sec", "mean"),
        )
        .reset_index()
    )
    summary = summary[["function", "algorithm", "best", "mean", "std", "median", "time_mean"]]
    summary.to_csv(tables_dir / "summary_by_func.csv", index=False)

    wilcoxon_rows: list[dict[str, object]] = []
    for function, _ in FUNCTIONS:
        function_rows = raw[raw["function"] == function]
        pso_rows = function_rows.loc[
            function_rows["algorithm"] == "PSO", ["run", "seed", "best_f"]
        ]
        woa_rows = function_rows.loc[
            function_rows["algorithm"] == "WOA", ["run", "seed", "best_f"]
        ]
        paired = pso_rows.merge(
            woa_rows,
            on=["run", "seed"],
            suffixes=("_PSO", "_WOA"),
            validate="one_to_one",
        )
        wilcoxon_rows.extend(
            {
                "function": function,
                "run": int(row.run),
                "best_f_PSO": float(row.best_f_PSO),
                "best_f_WOA": float(row.best_f_WOA),
            }
            for row in paired.itertuples(index=False)
        )
    wilcoxon_input = pd.DataFrame(
        wilcoxon_rows,
        columns=["function", "run", "best_f_PSO", "best_f_WOA"],
    )
    wilcoxon_input.to_csv(tables_dir / "wilcoxon_input.csv", index=False)

    convergence = pd.DataFrame({"iteration": np.arange(1, MAX_ITER + 1)})
    for function, _ in FUNCTIONS:
        for algorithm in ALGORITHMS:
            values = np.asarray(curves[(function, algorithm)], dtype=float)
            convergence[f"{function}_{algorithm}"] = values.mean(axis=0)
    convergence.to_csv(tables_dir / "convergence_mean.csv", index=False)

    for function, _ in FUNCTIONS:
        _plot_convergence(function, curves, figures_dir)
    _plot_boxplots(raw, figures_dir)
    _write_results_readme(output_dir / "README_results.md")
    _print_checklist()

    saved_raw = pd.read_csv(raw_path)
    saved_summary = pd.read_csv(tables_dir / "summary_by_func.csv")
    saved_wilcoxon = pd.read_csv(tables_dir / "wilcoxon_input.csv")
    saved_convergence = pd.read_csv(tables_dir / "convergence_mean.csv")
    print("\n=== Tự kiểm tra ===")
    print(f"all_runs.csv đúng 360 dòng? {len(saved_raw) == 360} ({len(saved_raw)})")
    print(f"wilcoxon_input.csv đúng 180 dòng? "
          f"{len(saved_wilcoxon) == 180} ({len(saved_wilcoxon)})")
    print(f"summary_by_func.csv đúng 12 dòng? "
          f"{len(saved_summary) == 12} ({len(saved_summary)})")
    print(f"convergence_mean.csv đúng 500 dòng? "
          f"{len(saved_convergence) == MAX_ITER} ({len(saved_convergence)})")

    invalid_rows = ~np.isfinite(saved_raw["best_f"].to_numpy(dtype=float))
    invalid_count = int(invalid_rows.sum())
    print(f"Có dòng nào best_f = inf/nan không? {invalid_count > 0} ({invalid_count} dòng)")
    if invalid_count:
        print(saved_raw.loc[invalid_rows, ["function", "algorithm", "run", "seed", "best_f"]])

    sphere_means = summary[summary["function"] == "Sphere"].set_index("algorithm")["mean"]
    for algorithm in ALGORITHMS:
        sphere_mean = float(sphere_means.loc[algorithm])
        passed = sphere_mean < 1e-3
        print(f"Sphere mean best_f của {algorithm} < 1e-3? {passed} ({sphere_mean:.6e})")
        if not passed:
            print(f"  CẢNH BÁO: kiểm tra kết quả {algorithm} trên Sphere trước khi freeze.")


if __name__ == "__main__":
    main()
