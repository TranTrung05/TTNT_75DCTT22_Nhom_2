"""Whale Optimization Algorithm (WOA) - Mirjalili & Lewis (2016).

Mô phỏng chiến thuật săn mồi "lưới bong bóng" của cá voi lưng gù. Con mồi là
lời giải tốt nhất hiện tại X*. Mỗi vòng lặp t, với mỗi cá voi:

    a giảm tuyến tính từ 2 về 0;   A = 2*a*r - a;   C = 2*r
    p ~ U[0, 1],  l ~ U[-1, 1],    b = 1 (hằng số xoắn ốc)

    p < 0.5 và |A| < 1 : bao vây con mồi    X = X* - A*|C*X* - X|
    p < 0.5 và |A| >= 1: tìm kiếm/khám phá   X = X_rand - A*|C*X_rand - X|
    p >= 0.5           : tấn công xoắn ốc   X = |X* - X| * e^(b*l) * cos(2πl) + X*

Giống mã gốc của tác giả, A và C là vô hướng cho mỗi cá voi (r1, r2 rút một lần
cho mỗi cá voi mỗi vòng lặp), nên điều kiện |A| < 1 xét trên một số duy nhất.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.utils import evaluate, make_rng, normalize_bounds, pad_curve


def woa(func: Callable, dim: int, bounds, N: int = 30, T: int = 500, seed: int | None = None,
        b: float = 1.0, tol: float | None = None, patience: int | None = None,
        callback: Callable | None = None, history: list | None = None):
    """Tối ưu (cực tiểu hoá) `func` bằng WOA.

    Tham số
    -------
    func     : hàm mục tiêu, nhận vector (D,) (hoặc ma trận (N, D) nếu vectorized).
    dim      : số chiều D.
    bounds   : (lb, ub), mỗi phần tử là số vô hướng hoặc mảng (D,).
    N, T     : số cá voi và số vòng lặp tối đa.
    seed     : seed cho np.random.default_rng.
    b        : hằng số xác định hình dạng xoắn ốc logarit.
    tol      : (tuỳ chọn) dừng khi best < tol.
    patience : (tuỳ chọn) dừng khi best không cải thiện sau `patience` vòng liên tiếp.
    callback : (tuỳ chọn) gọi callback(t, X) ngay trước mỗi lần đánh giá quần thể.
    history  : (tuỳ chọn) list rỗng; nếu truyền vào, mỗi vòng (kể cả lúc khởi tạo) được
               ghi thêm một dict trạng thái {X, best, best_f, a, branch, target}, trong đó
               branch[i] = 0 (bao vây), 1 (khám phá), 2 (xoắn ốc) và target[i] là điểm cá
               voi i bám theo (X* hoặc X_rand). Không ảnh hưởng tới kết quả.

    Trả về
    ------
    best_x, best_f, curve (list độ dài T, best fitness sau mỗi vòng lặp)
    """
    rng = make_rng(seed)
    lb, ub = normalize_bounds(bounds, dim)

    # --- Khởi tạo quần thể và xác định con mồi (lời giải tốt nhất) X*
    X = rng.uniform(lb, ub, size=(N, dim))
    if callback is not None:
        callback(-1, X)
    fit = evaluate(func, X)
    k = int(np.argmin(fit))
    best_x = X[k].copy()
    best_f = float(fit[k])

    curve: list[float] = []
    no_improve = 0
    if history is not None:
        history.append({"X": X.copy(), "best": best_x.copy(), "best_f": best_f, "a": 2.0,
                        "branch": np.full(N, -1), "target": np.repeat(best_x[None], N, 0)})

    for t in range(T):
        # a giảm tuyến tính từ 2 về 0 theo vòng lặp
        a = 2.0 - 2.0 * t / T

        # Các đại lượng ngẫu nhiên cho từng cá voi (shape (N, 1) để broadcast theo chiều)
        r1 = rng.random((N, 1))
        r2 = rng.random((N, 1))
        A = 2.0 * a * r1 - a            # A thuộc [-a, a]
        C = 2.0 * r2                    # C thuộc [0, 2]
        p = rng.random(N)               # chọn giữa bao vây/khám phá và xoắn ốc
        l = rng.uniform(-1.0, 1.0, size=(N, 1))

        # Chỉ số cá voi ngẫu nhiên cho nhánh khám phá
        rand_idx = rng.integers(0, N, size=N)
        X_rand = X[rand_idx]

        shrink = p < 0.5
        encircle = shrink & (np.abs(A[:, 0]) < 1.0)   # nhánh 1
        explore = shrink & (np.abs(A[:, 0]) >= 1.0)   # nhánh 2
        spiral = ~shrink                              # nhánh 3

        X_new = np.empty_like(X)

        # Nhánh 1 - bao vây con mồi (khai thác): tiến lại gần X*
        D_best = np.abs(C * best_x - X)
        X_new[encircle] = (best_x - A * D_best)[encircle]

        # Nhánh 2 - tìm kiếm con mồi (khám phá): |A| >= 1 đẩy cá voi đi xa,
        # bám theo một cá voi ngẫu nhiên thay vì X*
        D_rand = np.abs(C * X_rand - X)
        X_new[explore] = (X_rand - A * D_rand)[explore]

        # Nhánh 3 - tấn công theo đường xoắn ốc logarit quanh X*
        D_prime = np.abs(best_x - X)
        X_spiral = D_prime * np.exp(b * l) * np.cos(2.0 * np.pi * l) + best_x
        X_new[spiral] = X_spiral[spiral]

        if history is not None:
            # Điểm mà mỗi cá voi bám theo ở vòng này (X* cũ hoặc cá voi ngẫu nhiên)
            branch = np.where(encircle, 0, np.where(explore, 1, 2))
            target = np.where(explore[:, None], X_rand, best_x)

        # Kẹp vị trí trong biên trước khi đánh giá
        X = np.clip(X_new, lb, ub)
        if callback is not None:
            callback(t, X)

        # Đánh giá và cập nhật con mồi X*
        fit = evaluate(func, X)
        k = int(np.argmin(fit))
        if fit[k] < best_f:
            best_f = float(fit[k])
            best_x = X[k].copy()
            no_improve = 0
        else:
            no_improve += 1

        curve.append(best_f)
        if history is not None:
            history.append({"X": X.copy(), "best": best_x.copy(), "best_f": best_f, "a": a,
                            "branch": branch, "target": target})

        if tol is not None and best_f < tol:
            break
        if patience is not None and no_improve >= patience:
            break

    return best_x, best_f, pad_curve(curve, T)
