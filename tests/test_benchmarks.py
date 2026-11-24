"""Kiểm tra các hàm benchmark trả về đúng f* tại điểm tối ưu đã biết."""

import numpy as np
import pytest

from src.benchmarks import BENCHMARKS, get_benchmark, six_hump_camel


@pytest.mark.parametrize("name", [n for n, b in BENCHMARKS.items() if not b.fixed_dim])
@pytest.mark.parametrize("dim", [2, 10, 30])
def test_optimum_value(name, dim):
    bm = BENCHMARKS[name]
    x = bm.x_opt(dim)
    # Schwefel dạng dịch có sai số ~1.27e-5 * D do hằng số 418.9829 được làm tròn
    atol = 1e-3 if name == "schwefel" else 1e-12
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
