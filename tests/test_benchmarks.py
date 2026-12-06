"""Kiểm tra các hàm benchmark trả về đúng f* tại điểm tối ưu đã biết."""

import numpy as np
import pytest

from src.benchmarks import BENCHMARKS, SHIFTABLE, get_benchmark, six_hump_camel


@pytest.mark.parametrize("name", [n for n, b in BENCHMARKS.items() if not b.fixed_dim])
@pytest.mark.parametrize("dim", [2, 10, 30])
def test_optimum_value(name, dim):
    bm = BENCHMARKS[name]
    x = bm.x_opt(dim)
    # Schwefel dạng dịch có sai số ~1.27e-5 * D do hằng số 418.9829 được làm tròn
    atol = 1e-3 if name.startswith("schwefel") else 1e-12
    assert bm.func(x) == pytest.approx(bm.f_opt, abs=atol)


def test_f16_known_point():
    assert six_hump_camel(np.array([0.0898, -0.7126])) == pytest.approx(-1.0316, abs=1e-4)
    bm = get_benchmark("f16")
    assert bm.func(bm.x_opt(2)) == pytest.approx(bm.f_opt, abs=1e-7)


def test_f16_symmetric_optimum():
    assert six_hump_camel(np.array([-0.0898, 0.7126])) == pytest.approx(-1.0316, abs=1e-4)


def test_f16_rejects_wrong_dim():
    with pytest.raises(ValueError):
        six_hump_camel(np.zeros(3))


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_vectorized_matches_rowwise(name):
    bm = BENCHMARKS[name]
    rng = np.random.default_rng(0)
    lb, ub = bm.bounds
    X = rng.uniform(lb, ub, size=(7, bm.dim))
    batch = bm.func(X)
    rows = np.array([bm.func(x) for x in X])
    assert batch.shape == (7,)
    np.testing.assert_allclose(batch, rows)


def test_get_benchmark_unknown():
    with pytest.raises(KeyError):
        get_benchmark("khong_co")


@pytest.mark.parametrize("name", SHIFTABLE)
def test_shifted_optimum_moved_off_center(name):
    """Bản dời có cùng f* nhưng nghiệm tối ưu không nằm ở gốc hay trên đường chéo."""
    base, sh = BENCHMARKS[name], BENCHMARKS[f"{name}_shift"]
    d = 30
    lb, ub = sh.bounds
    x = sh.x_opt(d)
    assert np.all(x >= lb) and np.all(x <= ub)
    assert np.ptp(x) > 0.1 * (ub - lb)              # các toạ độ khác nhau rõ rệt
    assert sh.func(x) == pytest.approx(base.func(base.x_opt(d)), abs=1e-9)
    # điểm tối ưu cũ không còn là tối ưu
    assert sh.func(base.x_opt(d)) > base.f_opt + 1.0


def test_shift_is_deterministic():
    from src.benchmarks import shift_vector
    np.testing.assert_array_equal(shift_vector("sphere", 10), shift_vector("sphere", 30)[:10])
