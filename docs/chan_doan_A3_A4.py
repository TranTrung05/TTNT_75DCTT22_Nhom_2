"""Chẩn đoán độ lệch A3/A4 so với đề cương: chạy các biến thể cài đặt (không sửa code chính).

Chạy từ thư mục gốc:  python docs/chan_doan_A3_A4.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # thư mục gốc project
from src.benchmarks import sphere  # noqa: E402

def pso_v(D=30, N=30, T=500, seed=0, w=0.7, c1=1.5, c2=1.5, vmax=20., lb=-100, ub=100,
          scalar_r=False, v0="uniform", boundary="clip"):
    rng = np.random.default_rng(seed)
    X = rng.uniform(lb, ub, (N, D))
    V = rng.uniform(-vmax, vmax, (N, D)) if v0 == "uniform" else np.zeros((N, D))
    f = sphere(X); P = X.copy(); pf = f.copy(); g = P[pf.argmin()].copy(); gf = pf.min()
    for t in range(T):
        shape = (N, 1) if scalar_r else (N, D)
        r1, r2 = rng.random(shape), rng.random(shape)
        V = np.clip(w*V + c1*r1*(P-X) + c2*r2*(g-X), -vmax, vmax)
        X = X + V
        if boundary == "clip":
            X = np.clip(X, lb, ub)
        f = sphere(X)
        if boundary == "penalty":
            f = np.where(np.any((X < lb) | (X > ub), axis=1), np.inf, f)
        m = f < pf; P[m] = X[m]; pf[m] = f[m]
        if pf.min() < gf: gf = pf.min(); g = P[pf.argmin()].copy()
    return gf

def woa_v(D=30, N=30, T=500, seed=0, per_dim=False, l_mode="sym", lb=-100, ub=100):
    rng = np.random.default_rng(seed)
    X = rng.uniform(lb, ub, (N, D)); f = sphere(X); b = X[f.argmin()].copy(); bf = f.min()
    for t in range(T):
        a = 2 - 2*t/T; a2 = -1 - t/T
        shape = (N, D) if per_dim else (N, 1)
        A = 2*a*rng.random(shape) - a; C = 2*rng.random(shape)
        p = rng.random(N)
        l = rng.uniform(-1, 1, (N, 1)) if l_mode == "sym" else (a2-1)*rng.random((N, 1)) + 1
        Xr = X[rng.integers(0, N, N)]
        absA = np.abs(A).mean(1) if per_dim else np.abs(A[:, 0])
        enc = (p < .5) & (absA < 1); exp_ = (p < .5) & (absA >= 1)
        Xn = np.abs(b - X)*np.exp(l)*np.cos(2*np.pi*l) + b
        Xn[enc] = (b - A*np.abs(C*b - X))[enc]
        Xn[exp_] = (Xr - A*np.abs(C*Xr - X))[exp_]
        X = np.clip(Xn, lb, ub); f = sphere(X)
        if f.min() < bf: bf = f.min(); b = X[f.argmin()].copy()
    return bf

def stat(fn, **kw):
    r = np.array([fn(seed=2026+k, **kw) for k in range(30)])
    return f"mean={r.mean():.2e} median={np.median(r):.2e} best={r.min():.2e}"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

print("== PSO Sphere D=30, v_max=20 (tham chiếu ~0.55) ==")
print("cài đặt hiện tại (r theo chiều, v0 ngẫu nhiên):", stat(pso_v))
print("r1,r2 vô hướng theo hạt                       :", stat(pso_v, scalar_r=True))
print("v0 = 0                                        :", stat(pso_v, v0="zero"))
print("biên kiểu phạt (không kẹp)                    :", stat(pso_v, boundary="penalty"))
print("w = 0.9 (thay vì 0.7)                         :", stat(pso_v, w=0.9))
print("w = 1.0 (PSO gốc không quán tính)             :", stat(pso_v, w=1.0))
print("T = 100                                       :", stat(pso_v, T=100))
print("T = 200                                       :", stat(pso_v, T=200))
print()
print("== WOA Sphere D=30 (tham chiếu ~4.16e-37) ==")
print("cài đặt hiện tại (A,C vô hướng/cá voi, l∈[-1,1]):", stat(woa_v))
print("l ∈ [a2,1] như mã MATLAB gốc                    :", stat(woa_v, l_mode="orig"))
print("A, C theo từng chiều                            :", stat(woa_v, per_dim=True))
print("A, C theo từng chiều + l gốc                    :", stat(woa_v, per_dim=True, l_mode="orig"))
print("T = 250                                         :", stat(woa_v, T=250))
