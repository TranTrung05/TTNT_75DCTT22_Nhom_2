"""Thống kê kết quả và kiểm định Wilcoxon signed-rank giữa PSO và WOA.

Lưu ý: luôn import module này dưới dạng `experiments.statistics` (chạy từ thư mục gốc),
không chạy trực tiếp trong thư mục experiments/ để tránh trùng tên module chuẩn `statistics`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.config import ALPHA
from src.utils import save_csv

GROUP_KEYS = ["exp", "algo", "func", "dim"]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Best / Mean / Std / Worst / Mean time theo (thực nghiệm, thuật toán, hàm, D).

    Std là độ lệch chuẩn mẫu (ddof = 1).
    """
    g = raw.groupby(GROUP_KEYS, sort=False)
    summary = g.agg(
        runs=("best_f", "size"),
        best=("best_f", "min"),
        mean=("best_f", "mean"),
        std=("best_f", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
        worst=("best_f", "max"),
        mean_time_s=("time_s", "mean"),
    ).reset_index()
    return summary


def summary_markdown(summary: pd.DataFrame) -> str:
    """Bảng markdown, số viết dạng khoa học (1.23e-05) để dán vào báo cáo."""
    header = ("| Thực nghiệm | Thuật toán | Hàm | D | Best | Mean | Std | Worst | Mean time (s) |\n"
              "|---|---|---|---|---|---|---|---|---|")
    lines = [header]
    for r in summary.itertuples(index=False):
        lines.append(
            f"| {r.exp} | {r.algo.upper()} | {r.func} | {r.dim} | {r.best:.2e} | {r.mean:.2e} "
            f"| {r.std:.2e} | {r.worst:.2e} | {r.mean_time_s:.2e} |"
        )
    return "\n".join(lines) + "\n"


def wilcoxon_pair(pso_f: np.ndarray, woa_f: np.ndarray, alpha: float = ALPHA) -> dict:
    """Kiểm định Wilcoxon signed-rank cặp (cùng seed) giữa PSO và WOA.

    Kết luận được viết theo góc nhìn của WOA so với PSO:
      "+" : WOA tốt hơn PSO có ý nghĩa thống kê (p < alpha)
      "−" : WOA kém hơn PSO có ý nghĩa thống kê
      "≈" : không khác biệt có ý nghĩa (kể cả khi hai mảng giống hệt nhau)
    """
    pso_f = np.asarray(pso_f, dtype=float)
    woa_f = np.asarray(woa_f, dtype=float)
    diff = pso_f - woa_f          # > 0 nghĩa là WOA cho giá trị nhỏ hơn (tốt hơn)

    if np.all(diff == 0):
        # scipy báo lỗi khi mọi hiệu bằng 0: hai thuật toán cho kết quả như nhau
        return {"statistic": np.nan, "p_value": 1.0, "result": "≈", "winner": "hoà",
                "note": "mọi hiệu bằng 0"}

    try:
        res = wilcoxon(pso_f, woa_f)
        stat, p = float(res.statistic), float(res.pvalue)
    except ValueError as exc:     # phòng trường hợp scipy vẫn từ chối dữ liệu
        return {"statistic": np.nan, "p_value": 1.0, "result": "≈", "winner": "hoà",
                "note": str(exc)}

    # Hướng khác biệt: theo trung vị của hiệu, nếu bằng 0 thì theo trung bình
    direction = np.median(diff)
    if direction == 0:
        direction = np.mean(diff)

    if np.isnan(p) or p >= alpha:
        result, winner = "≈", "hoà"
    elif direction > 0:
        result, winner = "+", "WOA"
    else:
        result, winner = "−", "PSO"
    return {"statistic": stat, "p_value": p, "result": result, "winner": winner, "note": ""}


def wilcoxon_table(raw: pd.DataFrame, exps: tuple[str, ...] = ("B", "C", "D")) -> pd.DataFrame:
    """Chạy Wilcoxon cho từng (thực nghiệm, hàm, D) có cả PSO và WOA."""
    rows = []
    sub = raw[raw.exp.isin(exps)]
    for (exp, func, dim), g in sub.groupby(["exp", "func", "dim"], sort=False):
        p = g[g.algo == "pso"].sort_values("run")
        w = g[g.algo == "woa"].sort_values("run")
        if p.empty or w.empty:
            continue
        # ghép cặp theo seed để đảm bảo cùng điều kiện khởi đầu ngẫu nhiên
        merged = p.merge(w, on="seed", suffixes=("_pso", "_woa"))
        test = wilcoxon_pair(merged.best_f_pso.to_numpy(), merged.best_f_woa.to_numpy())
        rows.append({
            "exp": exp, "func": func, "dim": dim, "n": len(merged),
            "pso_mean": merged.best_f_pso.mean(), "woa_mean": merged.best_f_woa.mean(),
            "pso_median": merged.best_f_pso.median(), "woa_median": merged.best_f_woa.median(),
            **test,
        })
    return pd.DataFrame(rows)


def write_statistics(raw: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ghi summary.csv, summary.md và wilcoxon.csv vào out_dir."""
    summary = summarize(raw)
    save_csv(summary, out_dir / "summary.csv")
    (out_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")

    wil = wilcoxon_table(raw)
    if not wil.empty:
        save_csv(wil, out_dir / "wilcoxon.csv")
    return summary, wil


def load_raw(out_dir: Path) -> pd.DataFrame:
    """Đọc lại toàn bộ kết quả raw đã lưu (dùng khi chỉ muốn thống kê/vẽ lại)."""
    files = sorted((out_dir / "raw").glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
