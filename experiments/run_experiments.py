"""Chạy các cấu hình thực nghiệm và lưu kết quả thô.

Với mỗi cấu hình sinh ra:
  results/raw/<tag>.csv    : mỗi dòng là một lần chạy (algo, func, dim, run, seed, best_f, time_s, best_x)
  results/curves/<tag>.csv : ma trận runs × T các đường hội tụ
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.config import RunConfig
from src.benchmarks import get_benchmark
from src.pso import pso
from src.utils import format_vector, run_seed, save_csv, timer
from src.woa import woa

ALGORITHMS = {"pso": pso, "woa": woa}


def run_config(cfg: RunConfig, runs: int, out_dir: Path) -> pd.DataFrame:
    """Chạy một cấu hình `runs` lần độc lập, lưu raw + curves, trả về DataFrame raw."""
    bm = get_benchmark(cfg.func)
    algo = ALGORITHMS[cfg.algo]

    rows, curves = [], []
    for k in range(runs):
        seed = run_seed(k)
        with timer() as t:
            best_x, best_f, curve = algo(bm.func, cfg.dim, cfg.domain, N=cfg.N, T=cfg.T,
                                         seed=seed, **cfg.full_params)
        rows.append({
            "exp": cfg.exp, "algo": cfg.algo, "func": cfg.func, "dim": cfg.dim,
            "run": k, "seed": seed, "best_f": best_f, "time_s": t["elapsed"],
            "best_x": format_vector(best_x),
        })
        curves.append(curve)

    raw = pd.DataFrame(rows)
    save_csv(raw, out_dir / "raw" / f"{cfg.tag}.csv")

    curve_df = pd.DataFrame(np.asarray(curves),
                            columns=[f"iter_{i + 1}" for i in range(cfg.T)])
    curve_df.insert(0, "run", range(runs))
    save_csv(curve_df, out_dir / "curves" / f"{cfg.tag}.csv")
    return raw


def run_all(configs: list[RunConfig], runs: int, out_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """Chạy lần lượt mọi cấu hình, in tiến độ ngắn gọn, trả về toàn bộ kết quả raw."""
    frames = []
    for i, cfg in enumerate(configs, 1):
        raw = run_config(cfg, runs, out_dir)
        frames.append(raw)
        if verbose:
            print(f"  [{i:>2}/{len(configs)}] {cfg.tag:<28} "
                  f"mean={raw.best_f.mean():.3e}  best={raw.best_f.min():.3e}  "
                  f"t={raw.time_s.sum():.1f}s", flush=True)
    return pd.concat(frames, ignore_index=True)


def load_curves(out_dir: Path, tag: str) -> np.ndarray:
    """Đọc ma trận đường hội tụ (runs × T) của một cấu hình."""
    df = pd.read_csv(out_dir / "curves" / f"{tag}.csv")
    return df.drop(columns="run").to_numpy()
