"""Particle Swarm Optimization (PSO).

Mỗi hạt i có vị trí x_i, vận tốc v_i và vị trí tốt nhất của riêng nó pBest_i;
cả bầy chia sẻ vị trí tốt nhất toàn cục gBest. Mỗi vòng lặp:

    v = w*v + c1*r1*(pBest - x) + c2*r2*(gBest - x),   kẹp v trong [-v_max, v_max]
    x = x + v,                                          vượt biên thì đưa về biên gần nhất
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.utils import evaluate, make_rng, normalize_bounds, pad_curve


def pso(func: Callable, dim: int, bounds, N: int = 30, T: int = 100, seed: int | None = None,
        w: float = 0.7, c1: float = 1.5, c2: float = 1.5, v_max=0.5,
        tol: float | None = None, patience: int | None = None,
        callback: Callable | None = None, history: list | None = None):
    """Tối ưu (cực tiểu hoá) `func` bằng PSO.

    Tham số
    -------
    func     : hàm mục tiêu, nhận vector (D,) (hoặc ma trận (N, D) nếu vectorized).
    dim      : số chiều D.
    bounds   : (lb, ub), mỗi phần tử là số vô hướng hoặc mảng (D,).
    N, T     : kích thước bầy và số vòng lặp tối đa.
    seed     : seed cho np.random.default_rng.
    w, c1, c2: hệ số quán tính, hệ số nhận thức, hệ số xã hội.
    v_max    : vận tốc tối đa (số vô hướng hoặc mảng (D,)).
    tol      : (tuỳ chọn) dừng khi gBest < tol.
    patience : (tuỳ chọn) dừng khi gBest không cải thiện sau `patience` vòng liên tiếp.
    callback : (tuỳ chọn) gọi callback(t, X) ngay trước mỗi lần đánh giá quần thể
               (dùng cho test kiểm tra biên).
    history  : (tuỳ chọn) list rỗng; nếu truyền vào, mỗi vòng (kể cả lúc khởi tạo) được
               ghi thêm một dict trạng thái {X, V, pbest, gbest, gbest_f, n_improved}
               (dùng cho app mô phỏng). Không ảnh hưởng tới kết quả hay dãy số ngẫu nhiên.

    Trả về
    ------
    best_x : vị trí gBest (D,)
    best_f : giá trị gBest
    curve  : list độ dài T, best fitness sau mỗi vòng lặp
    """
    rng = make_rng(seed)
    lb, ub = normalize_bounds(bounds, dim)
    v_max = np.broadcast_to(np.asarray(v_max, dtype=float), (dim,))

    # --- Khởi tạo: vị trí ngẫu nhiên đều trong miền, vận tốc ngẫu nhiên trong [-v_max, v_max]
    X = rng.uniform(lb, ub, size=(N, dim))
    V = rng.uniform(-v_max, v_max, size=(N, dim))
    if callback is not None:
        callback(-1, X)
    fit = evaluate(func, X)

    # pBest của từng hạt và gBest của cả bầy
    pbest_x = X.copy()
    pbest_f = fit.copy()
    g = int(np.argmin(pbest_f))
    gbest_x = pbest_x[g].copy()
    gbest_f = float(pbest_f[g])

    curve: list[float] = []
    no_improve = 0  # số vòng liên tiếp gBest không cải thiện
    if history is not None:
        history.append({"X": X.copy(), "V": V.copy(), "pbest": pbest_x.copy(),
                        "gbest": gbest_x.copy(), "gbest_f": gbest_f, "n_improved": 0})

    for t in range(T):
        # --- Cập nhật vận tốc (r1, r2 ngẫu nhiên theo từng hạt và từng chiều)
        r1 = rng.random((N, dim))
        r2 = rng.random((N, dim))
        V = w * V + c1 * r1 * (pbest_x - X) + c2 * r2 * (gbest_x - X)
        V = np.clip(V, -v_max, v_max)

        # --- Cập nhật vị trí, vượt biên thì kẹp về biên gần nhất
        X = np.clip(X + V, lb, ub)
        if callback is not None:
            callback(t, X)

        # --- Đánh giá và cập nhật pBest
        fit = evaluate(func, X)
        improved = fit < pbest_f
        pbest_x[improved] = X[improved]
        pbest_f[improved] = fit[improved]

        # --- Cập nhật gBest
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f:
            gbest_f = float(pbest_f[g])
            gbest_x = pbest_x[g].copy()
            no_improve = 0
        else:
            no_improve += 1

        curve.append(gbest_f)
        if history is not None:
            history.append({"X": X.copy(), "V": V.copy(), "pbest": pbest_x.copy(),
                            "gbest": gbest_x.copy(), "gbest_f": gbest_f,
                            "n_improved": int(np.sum(improved))})

        # --- Điều kiện dừng sớm (tuỳ chọn)
        if tol is not None and gbest_f < tol:
            break
        if patience is not None and no_improve >= patience:
            break

    return gbest_x, gbest_f, pad_curve(curve, T)
