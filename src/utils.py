"""Tiện ích dùng chung: đường dẫn, seed, biên, đánh giá hàm, đo thời gian, lưu CSV."""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd

# Thư mục gốc của project, tính từ vị trí file này (src/utils.py -> ..)
ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

# Seed gốc: lần chạy thứ k (k = 0, 1, ..., R-1) dùng seed = BASE_SEED + k
BASE_SEED = 2026


def run_seed(k: int) -> int:
    """Seed của lần chạy thứ k (đánh số từ 0)."""
    return BASE_SEED + k


def make_rng(seed: int | None) -> np.random.Generator:
    """Tạo bộ sinh số ngẫu nhiên riêng, không dùng trạng thái random toàn cục."""
    return np.random.default_rng(seed)


def normalize_bounds(bounds, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hoá bounds = (lb, ub) thành hai mảng shape (dim,).

    lb, ub có thể là số vô hướng (áp dụng cho mọi chiều) hoặc mảng theo từng chiều.
    """
    lb, ub = bounds
    lb = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()
    if np.any(lb >= ub):
        raise ValueError("Cần lb < ub ở mọi chiều")
    return lb, ub


def evaluate(func: Callable, X: np.ndarray) -> np.ndarray:
    """Đánh giá hàm mục tiêu cho cả quần thể X shape (N, D), trả về mảng (N,).

    Nếu hàm được đánh dấu `vectorized = True` thì gọi một lần cho cả ma trận,
    ngược lại gọi lần lượt từng hàng (hỗ trợ hàm người dùng tự viết).
    """
    if getattr(func, "vectorized", False):
        return np.asarray(func(X), dtype=float).reshape(len(X))
    return np.array([float(func(x)) for x in X])


def pad_curve(curve: list[float], T: int) -> list[float]:
    """Bù đường hội tụ cho đủ T phần tử bằng giá trị cuối (khi dừng sớm)."""
    if len(curve) < T:
        curve = curve + [curve[-1]] * (T - len(curve))
    return curve[:T]


@contextmanager
def timer() -> Iterator[dict]:
    """Đo thời gian thực thi: `with timer() as t: ...` rồi đọc t["elapsed"] (giây)."""
    info = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed"] = time.perf_counter() - start


def ensure_dir(path: Path) -> Path:
    """Tạo thư mục (kể cả thư mục cha) nếu chưa có."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(df: pd.DataFrame, path: Path) -> Path:
    """Lưu DataFrame ra CSV (UTF-8), tự tạo thư mục cha."""
    ensure_dir(path.parent)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def format_vector(x: np.ndarray) -> str:
    """Chuyển vector thành chuỗi các số cách nhau bởi dấu cách (để lưu vào CSV)."""
    return " ".join(f"{v:.10e}" for v in np.ravel(x))
