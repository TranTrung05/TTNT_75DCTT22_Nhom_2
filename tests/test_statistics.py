"""Kiểm tra thống kê và kiểm định Wilcoxon (kể cả trường hợp hai mảng giống hệt nhau)."""

import numpy as np
import pandas as pd

from experiments.statistics import summarize, summary_markdown, wilcoxon_pair


def test_wilcoxon_identical_arrays():
    a = np.zeros(30)
    res = wilcoxon_pair(a, a.copy())
    assert res["result"] == "≈" and res["p_value"] == 1.0


def test_wilcoxon_woa_better():
    rng = np.random.default_rng(0)
    pso = rng.uniform(1, 2, 30)
    woa = rng.uniform(0, 0.1, 30)
    res = wilcoxon_pair(pso, woa)
    assert res["result"] == "+" and res["winner"] == "WOA" and res["p_value"] < 0.05


def test_wilcoxon_pso_better():
    rng = np.random.default_rng(1)
    res = wilcoxon_pair(rng.uniform(0, 0.1, 30), rng.uniform(1, 2, 30))
    assert res["result"] == "−" and res["winner"] == "PSO"


def test_summary_and_markdown():
    raw = pd.DataFrame({
        "exp": ["B"] * 4, "algo": ["pso", "pso", "woa", "woa"], "func": ["sphere"] * 4,
        "dim": [30] * 4, "best_f": [1.0, 3.0, 1e-5, 3e-5], "time_s": [0.1] * 4,
    })
    s = summarize(raw)
    pso = s[s.algo == "pso"].iloc[0]
    assert pso["best"] == 1.0 and pso["worst"] == 3.0 and pso["mean"] == 2.0
    md = summary_markdown(s)
    assert "2.00e-05" in md and md.count("\n") == 4
