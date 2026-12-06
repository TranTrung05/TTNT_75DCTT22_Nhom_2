"""Các hàm benchmark dùng để đánh giá thuật toán tối ưu.

Mọi hàm đều được vector hoá: đầu vào `x` có shape (..., D), tính trên trục cuối,
nên có thể truyền một vector (D,) hoặc cả quần thể (N, D) cùng lúc.

Mỗi hàm đi kèm một đối tượng `Benchmark` chứa metadata: tên, miền mặc định,
số chiều mặc định, giá trị tối ưu f*, điểm tối ưu đã biết và loại hàm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Định nghĩa các hàm mục tiêu
# ---------------------------------------------------------------------------

def sphere(x: np.ndarray) -> np.ndarray:
    """F1 - Sphere: f(x) = Σ x_i². Tối ưu f* = 0 tại x = 0."""
    x = np.asarray(x, dtype=float)
    return np.sum(x**2, axis=-1)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    """Rosenbrock: f(x) = Σ [100(x_{i+1} - x_i²)² + (x_i - 1)²]. f* = 0 tại x = 1."""
    x = np.asarray(x, dtype=float)
    xi, xn = x[..., :-1], x[..., 1:]
    return np.sum(100.0 * (xn - xi**2) ** 2 + (xi - 1.0) ** 2, axis=-1)


def rastrigin(x: np.ndarray) -> np.ndarray:
    """Rastrigin: f(x) = 10D + Σ [x_i² - 10cos(2πx_i)]. f* = 0 tại x = 0."""
    x = np.asarray(x, dtype=float)
    d = x.shape[-1]
    return 10.0 * d + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1)


def ackley(x: np.ndarray) -> np.ndarray:
    """Ackley: f(x) = -20exp(-0.2√(Σx²/D)) - exp(Σcos(2πx)/D) + 20 + e. f* = 0 tại x = 0."""
    x = np.asarray(x, dtype=float)
    d = x.shape[-1]
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2, axis=-1) / d))
    term2 = -np.exp(np.sum(np.cos(2.0 * np.pi * x), axis=-1) / d)
    return term1 + term2 + 20.0 + np.e


def griewank(x: np.ndarray) -> np.ndarray:
    """Griewank: f(x) = Σx²/4000 - Π cos(x_i/√i) + 1. f* = 0 tại x = 0."""
    x = np.asarray(x, dtype=float)
    i = np.arange(1, x.shape[-1] + 1)
    return np.sum(x**2, axis=-1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=-1) + 1.0


SCHWEFEL_CONST = 418.9829


def schwefel(x: np.ndarray) -> np.ndarray:
    """Schwefel 2.26 dạng dịch: f(x) = 418.9829·D - Σ x_i·sin(√|x_i|).

    Dạng gốc có f* = -418.9829·D; cộng thêm 418.9829·D để f* ≈ 0, giúp so sánh
    và vẽ thang log giống các hàm khác. Tối ưu tại x_i ≈ 420.9687.
    Do hằng số được làm tròn 4 chữ số, giá trị tại điểm tối ưu là ≈ 1.27e-5·D
    (không đúng bằng 0).
    """
    x = np.asarray(x, dtype=float)
    d = x.shape[-1]
    return SCHWEFEL_CONST * d - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1)


def six_hump_camel(x: np.ndarray) -> np.ndarray:
    """F16 - Six-hump camel back (chỉ 2 chiều).

    f(x) = 4x1² - 2.1x1⁴ + x1⁶/3 + x1·x2 - 4x2² + 4x2⁴.
    f* = -1.0316285 tại (0.0898, -0.7126) và (-0.0898, 0.7126).
    """
    x = np.asarray(x, dtype=float)
    if x.shape[-1] != 2:
        raise ValueError("Six-hump camel chỉ xác định với D = 2")
    x1, x2 = x[..., 0], x[..., 1]
    return (4.0 * x1**2 - 2.1 * x1**4 + x1**6 / 3.0
            + x1 * x2 - 4.0 * x2**2 + 4.0 * x2**4)


# Đánh dấu là hàm vector hoá để thuật toán có thể đánh giá cả quần thể một lần
for _f in (sphere, rosenbrock, rastrigin, ackley, griewank, schwefel, six_hump_camel):
    _f.vectorized = True


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Benchmark:
    """Metadata của một hàm benchmark."""

    name: str                                   # tên ngắn, dùng trong tên file
    func: Callable[[np.ndarray], np.ndarray]    # hàm mục tiêu
    bounds: tuple[float, float]                 # miền mặc định (lb, ub)
    dim: int                                    # số chiều mặc định
    f_opt: float                                # giá trị tối ưu toàn cục
    kind: str                                   # "đơn đỉnh" hoặc "đa đỉnh"
    x_opt: Callable[[int], np.ndarray]          # điểm tối ưu đã biết, theo D
    fixed_dim: bool = False                     # True nếu hàm chỉ có 1 số chiều


BENCHMARKS: dict[str, Benchmark] = {
    "sphere": Benchmark("sphere", sphere, (-100.0, 100.0), 30, 0.0, "đơn đỉnh",
                        lambda d: np.zeros(d)),
    "rosenbrock": Benchmark("rosenbrock", rosenbrock, (-30.0, 30.0), 30, 0.0, "đơn đỉnh",
                            lambda d: np.ones(d)),
    "rastrigin": Benchmark("rastrigin", rastrigin, (-5.12, 5.12), 30, 0.0, "đa đỉnh",
                           lambda d: np.zeros(d)),
    "ackley": Benchmark("ackley", ackley, (-32.0, 32.0), 30, 0.0, "đa đỉnh",
                        lambda d: np.zeros(d)),
    "griewank": Benchmark("griewank", griewank, (-600.0, 600.0), 30, 0.0, "đa đỉnh",
                          lambda d: np.zeros(d)),
    "schwefel": Benchmark("schwefel", schwefel, (-500.0, 500.0), 30, 0.0, "đa đỉnh",
                          lambda d: np.full(d, 420.968746)),
    "f16": Benchmark("f16", six_hump_camel, (-5.0, 5.0), 2, -1.0316285, "đa đỉnh",
                     lambda d: np.array([0.08984201, -0.71265640]), fixed_dim=True),
}


# ---------------------------------------------------------------------------
# Biến thể dời nghiệm tối ưu (thực nghiệm D)
# ---------------------------------------------------------------------------
# Mọi hàm trên đều có tối ưu tại gốc toạ độ hoặc trên đường chéo x_1 = ... = x_D.
# Một số thuật toán (đặc biệt là WOA) bị kéo về các vùng này ("thiên lệch về tâm"),
# nên kết quả trên hàm gốc có thể tốt một cách giả tạo. Biến thể "_shift" dời nghiệm
# tối ưu tới một điểm cố định, khác nhau ở từng chiều:
#   g(x) = f(x - o)        o_i ∈ [-0.4·h, 0.4·h], h = (ub - lb)/2  (nghiệm tối ưu x* + o)
#   Schwefel: g(x) = f(s ⊙ x), s_i ∈ {-1, +1}                      (nghiệm tối ưu s ⊙ x*)
# (Schwefel đã tối ưu ở x_i ≈ 420.97 sát biên, nên đảo dấu thay vì tịnh tiến để nghiệm
# vẫn nằm trong miền.) Vector o, s sinh từ seed cố định nên mọi lần chạy đều giống nhau.

SHIFT_SEED = 777
_SHIFT_MAX_DIM = 1000
_SHIFT_U = np.random.default_rng(SHIFT_SEED).uniform(-1.0, 1.0, _SHIFT_MAX_DIM)
_SHIFT_SIGN = np.random.default_rng(SHIFT_SEED + 1).choice([-1.0, 1.0], _SHIFT_MAX_DIM)


def shift_vector(name: str, dim: int) -> np.ndarray:
    """Độ dời o (D,) của hàm `name` (0 với Schwefel)."""
    if name == "schwefel":
        return np.zeros(dim)
    lb, ub = BENCHMARKS[name].bounds
    return 0.4 * (ub - lb) / 2.0 * _SHIFT_U[:dim]


def sign_vector(name: str, dim: int) -> np.ndarray:
    """Vector dấu s (D,) của hàm `name` (toàn 1 trừ Schwefel)."""
    return _SHIFT_SIGN[:dim].copy() if name == "schwefel" else np.ones(dim)


def _make_shifted(base: Benchmark) -> Benchmark:
    name = base.name

    def g(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        d = x.shape[-1]
        return base.func((x - shift_vector(name, d)) * sign_vector(name, d))

    g.__name__ = f"{name}_shift"
    g.__doc__ = f"{base.func.__name__} với nghiệm tối ưu bị dời khỏi tâm / đường chéo."
    g.vectorized = True
    return Benchmark(f"{name}_shift", g, base.bounds, base.dim, base.f_opt, base.kind,
                     lambda d: base.x_opt(d) * sign_vector(name, d) + shift_vector(name, d))


SHIFTABLE = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank", "schwefel"]
for _name in SHIFTABLE:
    BENCHMARKS[f"{_name}_shift"] = _make_shifted(BENCHMARKS[_name])


def get_benchmark(name: str) -> Benchmark:
    """Lấy metadata theo tên (không phân biệt hoa thường)."""
    key = name.lower()
    if key not in BENCHMARKS:
        raise KeyError(f"Không có hàm benchmark '{name}'. Có: {list(BENCHMARKS)}")
    return BENCHMARKS[key]
