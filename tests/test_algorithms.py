"""Kiểm tra PSO và WOA: tái lập theo seed, biên, hội tụ, dạng của curve."""

import numpy as np
import pytest

from src.benchmarks import ackley, rastrigin, sphere
from src.pso import pso
from src.woa import woa

ALGOS = {"pso": pso, "woa": woa}


@pytest.mark.parametrize("algo", ALGOS)
def test_same_seed_same_result(algo):
    f = ALGOS[algo]
    r1 = f(rastrigin, 5, (-5.12, 5.12), N=20, T=50, seed=123)
    r2 = f(rastrigin, 5, (-5.12, 5.12), N=20, T=50, seed=123)
    np.testing.assert_array_equal(r1[0], r2[0])
    assert r1[1] == r2[1]
    assert r1[2] == r2[2]


@pytest.mark.parametrize("algo", ALGOS)
def test_different_seed_different_result(algo):
    f = ALGOS[algo]
    r1 = f(rastrigin, 5, (-5.12, 5.12), N=20, T=20, seed=1)
    r2 = f(rastrigin, 5, (-5.12, 5.12), N=20, T=20, seed=2)
    assert not np.array_equal(r1[0], r2[0])


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("bounds", [(-5.0, 5.0), (np.array([-1.0, 0.0, -10.0]), np.array([1.0, 2.0, -5.0]))])
def test_positions_within_bounds(algo, bounds):
    lb = np.broadcast_to(bounds[0], (3,))
    ub = np.broadcast_to(bounds[1], (3,))
    seen = []

    def check(t, X):
        seen.append(t)
        assert np.all(X >= lb) and np.all(X <= ub)

    # v_max lớn để PSO chắc chắn có hạt vượt biên trước khi kẹp
    params = {"v_max": 100.0} if algo == "pso" else {}
    best_x, _, _ = ALGOS[algo](sphere, 3, bounds, N=15, T=40, seed=7, callback=check, **params)
    assert len(seen) == 41  # khởi tạo + 40 vòng
    assert np.all(best_x >= lb) and np.all(best_x <= ub)


@pytest.mark.parametrize("algo", ALGOS)
def test_sphere_converges(algo):
    _, best_f, _ = ALGOS[algo](sphere, 10, (-100, 100), N=30, T=300, seed=2026)
    assert best_f < 1e-3


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("T", [1, 37, 200])
def test_curve_length_and_non_increasing(algo, T):
    _, best_f, curve = ALGOS[algo](ackley, 4, (-32, 32), N=10, T=T, seed=5)
    assert len(curve) == T
    assert all(b <= a for a, b in zip(curve, curve[1:]))
    assert curve[-1] == best_f


@pytest.mark.parametrize("algo", ALGOS)
def test_early_stop_tol_pads_curve(algo):
    T = 300
    _, best_f, curve = ALGOS[algo](sphere, 2, (-5, 5), N=20, T=T, seed=0, tol=1e-4)
    assert best_f < 1e-4
    assert len(curve) == T
    # dừng sớm: phần cuối được bù bằng giá trị cuối cùng
    assert curve[-1] == curve[-2] == best_f


@pytest.mark.parametrize("algo", ALGOS)
def test_patience_stops(algo):
    calls = []
    ALGOS[algo](lambda x: 1.0, 3, (-1, 1), N=5, T=100, seed=0, patience=4,
                callback=lambda t, X: calls.append(t))
    # hàm hằng: không bao giờ cải thiện -> dừng sau 4 vòng
    assert len(calls) == 1 + 4


def test_non_vectorized_function_supported():
    # hàm người dùng không có thuộc tính `vectorized`
    def f(x):
        return float(np.sum(np.abs(x)))

    _, best_f, curve = pso(f, 3, (-1, 1), N=10, T=20, seed=0)
    assert len(curve) == 20 and best_f >= 0


@pytest.mark.parametrize("algo", ALGOS)
def test_history_does_not_change_result(algo):
    """Ghi history (cho app mô phỏng) không được làm thay đổi kết quả hay dãy ngẫu nhiên."""
    f = ALGOS[algo]
    hist = []
    r1 = f(rastrigin, 2, (-5.12, 5.12), N=15, T=40, seed=7)
    r2 = f(rastrigin, 2, (-5.12, 5.12), N=15, T=40, seed=7, history=hist)
    np.testing.assert_array_equal(r1[0], r2[0])
    assert r1[2] == r2[2]
    assert len(hist) == 41                       # khởi tạo + 40 vòng
    assert all(h["X"].shape == (15, 2) for h in hist)
    key = "gbest_f" if algo == "pso" else "best_f"
    assert [h[key] for h in hist[1:]] == r2[2]   # khớp với curve
