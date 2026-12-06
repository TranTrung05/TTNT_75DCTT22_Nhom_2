"""Điểm chạy duy nhất của project: chạy thực nghiệm, thống kê và vẽ hình.

Ví dụ:
    python main.py                 # chạy A + B + D (30 lần mỗi cấu hình)
    python main.py --exp C         # chỉ chạy thực nghiệm C (ảnh hưởng số chiều)
    python main.py --exp D         # chỉ chạy thực nghiệm D (dời nghiệm tối ưu khỏi tâm)
    python main.py --exp all       # A + B + C + D
    python main.py --quick         # 5 lần chạy, T=100, để kiểm tra nhanh
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from experiments import config
from experiments.plots import plot_all
from experiments.run_experiments import run_all
from experiments.statistics import summary_markdown, write_statistics
from src.utils import ROOT_DIR, ensure_dir

EXP_CHOICES = {"A": ["A"], "B": ["B"], "C": ["C"], "D": ["D"], "all": ["A", "B", "C", "D"]}
DEFAULT_GROUPS = ["A", "B", "D"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="So sánh PSO và WOA trên các hàm benchmark")
    parser.add_argument("--exp", choices=list(EXP_CHOICES), default=None,
                        help="Thực nghiệm cần chạy (mặc định: A, B và D)")
    parser.add_argument("--runs", type=int, default=None,
                        help=f"Số lần chạy độc lập mỗi cấu hình (mặc định {config.RUNS})")
    parser.add_argument("--quick", action="store_true",
                        help=f"Kiểm tra nhanh: {config.QUICK_RUNS} lần chạy, T={config.QUICK_T}")
    parser.add_argument("--out", default="results",
                        help="Thư mục kết quả (tương đối so với thư mục gốc project)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    # In được tiếng Việt và ký hiệu ≈/− trên console Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    groups = EXP_CHOICES[args.exp] if args.exp else DEFAULT_GROUPS
    runs = args.runs or (config.QUICK_RUNS if args.quick else config.RUNS)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    ensure_dir(out_dir)

    configs = config.get_configs(groups, quick=args.quick)
    mode = " (quick)" if args.quick else ""
    print(f"Thực nghiệm {'+'.join(groups)}{mode}: {len(configs)} cấu hình × {runs} lần chạy "
          f"-> {out_dir}")

    start = time.perf_counter()
    raw = run_all(configs, runs, out_dir)

    print("Thống kê và kiểm định Wilcoxon...")
    summary, wil = write_statistics(raw, out_dir)

    print("Vẽ hình...")
    figures = plot_all(configs, raw, out_dir)
    elapsed = time.perf_counter() - start

    print("\n=== Bảng tóm tắt ===")
    print(summary_markdown(summary))
    if not wil.empty:
        print("=== Wilcoxon signed-rank (WOA so với PSO, α = %.2f) ===" % config.ALPHA)
        for r in wil.itertuples(index=False):
            print(f"  {r.exp} {r.func:<17} D={r.dim:<3} p={r.p_value:.3e}  {r.result}  thắng: {r.winner}")

    # Đối chiếu với kết quả tham chiếu trong đề cương
    a_cfgs = [c for c in configs if c.group == "A"]
    if a_cfgs:
        print("\n=== Đối chiếu thực nghiệm A với đề cương ===")
        for c in a_cfgs:
            row = summary[(summary.exp == c.exp)].iloc[0]
            print(f"  {c.exp} {c.algo.upper()} {c.func:<7} D={c.dim:<3} "
                  f"mean={row['mean']:.3e}  best={row['best']:.3e}  tham chiếu: {c.reference}")

    print(f"\nĐã lưu {len(figures)} hình vào {out_dir / 'figures'}")
    print(f"Tổng thời gian: {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
