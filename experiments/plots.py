"""Vẽ đường hội tụ trung bình và boxplot. Dùng backend "Agg" để chạy không cần màn hình."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.config import RunConfig  # noqa: E402
from experiments.run_experiments import load_curves  # noqa: E402
from src.benchmarks import get_benchmark  # noqa: E402
from src.utils import ensure_dir  # noqa: E402

DPI = 150
COLORS = {"pso": "#1f77b4", "woa": "#d62728"}
LABELS = {"pso": "PSO", "woa": "WOA"}
FUNC_NAMES = {
    "sphere": "Sphere (F1)", "rosenbrock": "Rosenbrock", "rastrigin": "Rastrigin",
    "ackley": "Ackley", "griewank": "Griewank", "schwefel": "Schwefel 2.26 (dịch)",
    "f16": "F16 Six-hump camel",
}
# Thực nghiệm D: các hàm đã dời nghiệm tối ưu
FUNC_NAMES.update({f"{k}_shift": f"{v} – dời tối ưu" for k, v in list(FUNC_NAMES.items())})

# Tên file cố định theo đề cương cho thực nghiệm A
A_FIGURES = {
    "hoi_tu_pso.png": ["A1"],
    "hoi_tu_woa.png": ["A2"],
    "hoi_tu_sphere.png": ["A3", "A4"],
}


def _finish(fig, ax, path: Path, positive: bool):
    """Đặt thang log nếu mọi giá trị dương, lưu hình PNG."""
    if positive:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    ensure_dir(path.parent)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_convergence(series: list[tuple[str, np.ndarray]], title: str, path: Path,
                     f_opt: float | None = None):
    """Vẽ nhiều đường hội tụ trung bình trên cùng một hình.

    series: danh sách (nhãn, ma trận runs × T).
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    positive = True
    for label, curves in series:
        mean = curves.mean(axis=0)
        positive &= bool(np.all(mean > 0))
        algo = label.split()[0].lower()
        ax.plot(np.arange(1, len(mean) + 1), mean, label=label,
                color=COLORS.get(algo), linewidth=1.8)
    if f_opt is not None and not positive:
        ax.axhline(f_opt, color="gray", linestyle="--", linewidth=1, label=f"f* = {f_opt}")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Giá trị tốt nhất (trung bình các lần chạy)")
    ax.set_title(title)
    ax.legend()
    _finish(fig, ax, path, positive)


def plot_boxplot(data: dict[str, np.ndarray], title: str, path: Path):
    """Boxplot best_f của các thuật toán."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    labels = list(data)
    bp = ax.boxplot([data[k] for k in labels], tick_labels=[LABELS[k] for k in labels],
                    patch_artist=True)
    for patch, k in zip(bp["boxes"], labels):
        patch.set_facecolor(COLORS[k])
        patch.set_alpha(0.45)
    ax.set_ylabel("best_f")
    ax.set_title(title)
    positive = all(np.all(v > 0) for v in data.values())
    _finish(fig, ax, path, positive)


def _label(cfg: RunConfig) -> str:
    return f"{LABELS[cfg.algo]} ({cfg.exp})" if cfg.group == "A" else LABELS[cfg.algo]


def plot_all(configs: list[RunConfig], raw: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Vẽ toàn bộ hình cho các cấu hình đã chạy, trả về danh sách file."""
    fig_dir = out_dir / "figures"
    by_exp = {}
    for c in configs:
        by_exp.setdefault(c.exp, []).append(c)
    saved: list[Path] = []

    # --- Thực nghiệm A: giữ tên file như đề cương
    for fname, exps in A_FIGURES.items():
        cfgs = [c for e in exps for c in by_exp.get(e, [])]
        if not cfgs:
            continue
        series = [(_label(c), load_curves(out_dir, c.tag)) for c in cfgs]
        c0 = cfgs[0]
        bm = get_benchmark(c0.func)
        lb, ub = c0.domain
        title = f"Hội tụ trên {FUNC_NAMES[c0.func]}, D={c0.dim}, miền [{lb:g}, {ub:g}]"
        path = fig_dir / fname
        plot_convergence(series, title, path, f_opt=bm.f_opt)
        saved.append(path)

    # --- Thực nghiệm B, C và D: hội tụ + boxplot cho từng (hàm, D)
    for exp in ("B", "C", "D"):
        cfgs = by_exp.get(exp, [])
        keys = sorted({(c.func, c.dim) for c in cfgs}, key=lambda k: (k[1], k[0]))
        for func, dim in keys:
            pair = [c for c in cfgs if c.func == func and c.dim == dim]
            series = [(_label(c), load_curves(out_dir, c.tag)) for c in pair]
            title = f"Hội tụ trung bình: {FUNC_NAMES[func]}, D={dim}"
            path = fig_dir / f"hoi_tu_{exp}_{func}_D{dim}.png"
            plot_convergence(series, title, path)
            saved.append(path)

            sub = raw[(raw.exp == exp) & (raw.func == func) & (raw.dim == dim)]
            data = {c.algo: sub[sub.algo == c.algo].best_f.to_numpy() for c in pair}
            path = fig_dir / f"boxplot_{exp}_{func}_D{dim}.png"
            plot_boxplot(data, f"Phân bố best_f: {FUNC_NAMES[func]}, D={dim}", path)
            saved.append(path)

    # --- Thực nghiệm C: giá trị trung bình theo số chiều
    c_raw = raw[raw.exp == "C"]
    if not c_raw.empty:
        for func, g in c_raw.groupby("func", sort=False):
            fig, ax = plt.subplots(figsize=(6, 4.5))
            positive = True
            for algo, ga in g.groupby("algo"):
                m = ga.groupby("dim").best_f.mean()
                positive &= bool(np.all(m > 0))
                ax.plot(m.index, m.values, marker="o", label=LABELS[algo], color=COLORS[algo])
            ax.set_xlabel("Số chiều D")
            ax.set_ylabel("best_f trung bình")
            ax.set_title(f"Ảnh hưởng của số chiều: {FUNC_NAMES[func]}")
            ax.set_xticks(sorted(g.dim.unique()))
            ax.legend()
            path = fig_dir / f"so_chieu_C_{func}.png"
            _finish(fig, ax, path, positive)
            saved.append(path)

    return saved
