"""Toàn bộ cấu hình thực nghiệm đặt ở MỘT chỗ.

Mỗi cấu hình (RunConfig) được chạy `RUNS` lần độc lập; lần chạy thứ k (k = 0..RUNS-1)
dùng seed = 2026 + k (xem src.utils.run_seed). PSO và WOA dùng CÙNG dãy seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from src.benchmarks import get_benchmark

# Số lần chạy độc lập cho mỗi cấu hình
RUNS = 30

# Chế độ --quick: ít lần chạy, ít vòng lặp, chỉ để kiểm tra pipeline
QUICK_RUNS = 5
QUICK_T = 100

# Mức ý nghĩa cho kiểm định Wilcoxon
ALPHA = 0.05

# Tham số mặc định của thuật toán (đúng như mô tả trong đề cương)
PSO_DEFAULTS = {"w": 0.7, "c1": 1.5, "c2": 1.5, "v_max": 0.5}
WOA_DEFAULTS = {"b": 1.0}

# Các hàm dùng trong thực nghiệm B và C
B_FUNCTIONS = ["sphere", "rosenbrock", "rastrigin", "ackley", "griewank", "schwefel"]
B_DIM, B_N, B_T = 30, 30, 500
C_DIMS = [10, 30, 50]

# Thực nghiệm D: cùng 6 hàm của B nhưng nghiệm tối ưu bị dời khỏi tâm (xem src.benchmarks)
D_FUNCTIONS = [f"{f}_shift" for f in B_FUNCTIONS]

# Hệ số v_max của PSO trong B/C: v_max = VMAX_RATIO * (ub - lb)
VMAX_RATIO = 0.1


@dataclass(frozen=True)
class RunConfig:
    """Một cấu hình thực nghiệm: (mã, thuật toán, hàm, D, N, T, tham số)."""

    exp: str                      # mã thực nghiệm: "A1".."A4", "B", "C", "D"
    algo: str                     # "pso" hoặc "woa"
    func: str                     # tên hàm trong src.benchmarks.BENCHMARKS
    dim: int
    N: int
    T: int
    bounds: tuple[float, float] | None = None   # None = dùng miền mặc định của hàm
    params: dict = field(default_factory=dict)  # tham số riêng của thuật toán
    note: str = ""                              # ghi chú (in ra bảng)
    reference: str = ""                         # kết quả tham chiếu trong đề cương

    @property
    def group(self) -> str:
        """Nhóm thực nghiệm: "A", "B", "C" hoặc "D"."""
        return self.exp[0]

    @property
    def domain(self) -> tuple[float, float]:
        return self.bounds if self.bounds is not None else get_benchmark(self.func).bounds

    @property
    def full_params(self) -> dict:
        """Tham số mặc định của thuật toán, ghi đè bằng `params`."""
        base = PSO_DEFAULTS if self.algo == "pso" else WOA_DEFAULTS
        return {**base, **self.params}

    @property
    def tag(self) -> str:
        """Tên dùng cho file kết quả: <exp>_<algo>_<func>_D<d>."""
        return f"{self.exp}_{self.algo}_{self.func}_D{self.dim}"


# ---------------------------------------------------------------------------
# Thực nghiệm A: tái lập số liệu trong đề cương
# ---------------------------------------------------------------------------
EXPERIMENT_A = [
    RunConfig("A1", "pso", "ackley", dim=2, N=30, T=100, bounds=(-5.0, 5.0),
              params={"tol": 1e-7, "v_max": 0.5}, note="tol=1e-7, v_max=0.5",
              reference="~6.42e-7"),
    RunConfig("A2", "woa", "f16", dim=2, N=30, T=500, params={"b": 1.0},
              note="b=1", reference="-1.0316"),
    RunConfig("A3", "woa", "sphere", dim=30, N=30, T=500, params={"b": 1.0},
              note="b=1", reference="~4.16e-37"),
    RunConfig("A4", "pso", "sphere", dim=30, N=30, T=500, params={"v_max": 20.0},
              note="v_max=20", reference="~0.55"),
]


# ---------------------------------------------------------------------------
# Thực nghiệm B, C, D: so sánh PSO và WOA trong cùng điều kiện
# ---------------------------------------------------------------------------
def _comparison(exp: str, dims: list[int], functions: list[str] = B_FUNCTIONS) -> list[RunConfig]:
    configs = []
    for d in dims:
        for fname in functions:
            lb, ub = get_benchmark(fname).bounds
            vmax = VMAX_RATIO * (ub - lb)
            configs.append(RunConfig(exp, "pso", fname, d, B_N, B_T,
                                     params={"v_max": vmax},
                                     note=f"v_max=0.1*(ub-lb)={vmax:g}"))
            configs.append(RunConfig(exp, "woa", fname, d, B_N, B_T, note="b=1"))
    return configs


EXPERIMENT_B = _comparison("B", [B_DIM])
EXPERIMENT_C = _comparison("C", C_DIMS)
EXPERIMENT_D = _comparison("D", [B_DIM], D_FUNCTIONS)

EXPERIMENTS = {"A": EXPERIMENT_A, "B": EXPERIMENT_B, "C": EXPERIMENT_C, "D": EXPERIMENT_D}


def get_configs(groups: list[str], quick: bool = False) -> list[RunConfig]:
    """Danh sách cấu hình cho các nhóm thực nghiệm; quick=True đặt T = QUICK_T."""
    configs = [c for g in groups for c in EXPERIMENTS[g]]
    if quick:
        configs = [replace(c, T=QUICK_T) for c in configs]
    return configs
