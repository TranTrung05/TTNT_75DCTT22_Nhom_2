"""App mô phỏng trực quan PSO và WOA trên các hàm benchmark D chiều.

Với D > 2, canvas vẽ hình chiếu của quần thể lên hai chiều đầu (x1, x2); ảnh nền là
lát cắt của hàm mục tiêu qua nghiệm tối ưu (các chiều còn lại cố định tại x*).

Chạy:
    streamlit run app.py

App dùng đúng các hàm `src.pso.pso` và `src.woa.woa` của project (tham số `history`
chỉ ghi lại trạng thái từng vòng để vẽ, không làm thay đổi kết quả). Hoạt ảnh được
vẽ bằng canvas trong `ui/simulator.html`.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from src.benchmarks import BENCHMARKS  # noqa: E402
from src.pso import pso  # noqa: E402
from src.woa import woa  # noqa: E402

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "ui" / "simulator.html"

FUNC_LABELS = {
    "sphere": "Sphere (đơn đỉnh)",
    "rosenbrock": "Rosenbrock (thung lũng hẹp)",
    "rastrigin": "Rastrigin (nhiều cực trị địa phương)",
    "ackley": "Ackley (đa đỉnh, phẳng ở xa)",
    "griewank": "Griewank (đa đỉnh, miền rộng)",
    "schwefel": "Schwefel 2.26 (tối ưu ở sát biên)",
    "f16": "F16 Six-hump camel (2 tối ưu toàn cục)",
}
ALGO_NAMES = {"pso": "PSO", "woa": "WOA"}
BRANCH_NAMES = ["bao vây", "khám phá", "xoắn ốc"]


# ---------------------------------------------------------------------------
# Hàm mục tiêu D chiều (có tuỳ chọn dời nghiệm tối ưu khỏi tâm)
# ---------------------------------------------------------------------------

def make_problem(name: str, shifted: bool, dim: int = 2):
    """Trả về (hàm vectorized, lb, ub, nghiệm tối ưu D chiều, f*).

    Khi `shifted` = True, nghiệm tối ưu bị dời khỏi gốc toạ độ / đường chéo
    (g(x) = f((x − o)·s)) để kiểm tra thuật toán có thiên lệch về tâm hay không.
    Schwefel vốn đã tối ưu ở x_i ≈ 420.97 nên chỉ đảo dấu các chiều chẵn (x2, x4, ...).
    Độ dời lặp lại theo mẫu (0.27, −0.19)·(ub − lb) cho các chiều.
    """
    bm = BENCHMARKS[name]
    if bm.fixed_dim:
        dim = 2
    lb, ub = (np.full(dim, float(v)) for v in bm.bounds)
    x_opt = np.asarray(bm.x_opt(dim), dtype=float)
    span = ub - lb
    alt = np.resize([1.0, -1.0], dim)
    if not shifted:
        o, s = np.zeros(dim), np.ones(dim)
    elif name == "schwefel":
        o, s = np.zeros(dim), alt
    else:
        o, s = np.resize([0.27, -0.19], dim) * span, np.ones(dim)

    def g(x):
        return bm.func((np.asarray(x, dtype=float) - o) * s)

    g.vectorized = True
    return g, lb, ub, x_opt * s + o, float(bm.f_opt)


@st.cache_data(show_spinner=False)
def terrain_png(name: str, shifted: bool, dim: int = 2, res: int = 180) -> str:
    """Ảnh nền địa hình hàm mục tiêu (màu theo log của f − f_min), dạng data URL.

    Với D > 2 là lát cắt theo (x1, x2), các chiều còn lại giữ tại nghiệm tối ưu.
    """
    g, lb, ub, x_opt, _ = make_problem(name, shifted, dim)
    xs = np.linspace(lb[0], ub[0], res)
    ys = np.linspace(lb[1], ub[1], res)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.tile(x_opt, (res * res, 1))
    pts[:, 0], pts[:, 1] = gx.ravel(), gy.ravel()
    z = g(pts).reshape(res, res)
    z = np.log1p(z - z.min())
    z = (z - z.min()) / (np.ptp(z) + 1e-12)
    rgb = plt.get_cmap("viridis")(z)[..., :3]
    rgb = 0.7 * rgb + 0.3  # làm nhạt bớt để các điểm nổi bật
    buf = io.BytesIO()
    plt.imsave(buf, np.flipud(rgb), format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Chạy thuật toán và đóng gói dữ liệu cho hoạt ảnh
# ---------------------------------------------------------------------------

def _r(a) -> list:
    """Lấy 2 chiều đầu (để vẽ) và làm tròn cho payload JSON gọn."""
    return np.round(np.asarray(a, dtype=float)[..., :2], 6).tolist()


@st.cache_data(show_spinner=False)
def simulate(algo: str, name: str, shifted: bool, N: int, T: int, seed: int,
             params: tuple, dim: int = 2) -> dict:
    g, lb, ub, _, _ = make_problem(name, shifted, dim)
    dim = lb.size
    params = dict(params)
    hist: list = []
    if algo == "pso":
        v_max = params.pop("vmax_ratio") * (ub - lb)
        _, best_f, curve = pso(g, dim, (lb, ub), N=N, T=T, seed=seed, v_max=v_max,
                               history=hist, **params)
    else:
        _, best_f, curve = woa(g, dim, (lb, ub), N=N, T=T, seed=seed, history=hist, **params)

    frames = []
    prev_f = None
    for t, h in enumerate(hist):
        if algo == "pso":
            f = h["gbest_f"]
            note = (f"Khởi tạo {N} hạt ngẫu nhiên đều trong miền; vận tốc ngẫu nhiên trong "
                    f"[−v_max, v_max]." if t == 0 else
                    f"{h['n_improved']}/{N} hạt tìm được vị trí tốt hơn pBest của chính nó. "
                    f"Tốc độ trung bình |v| = {np.mean(np.linalg.norm(h['V'], axis=1)):.4g}.")
            frame = {"X": _r(h["X"]), "best": _r(h["gbest"]), "f": f,
                     "pbest": _r(h["pbest"]), "nImp": h["n_improved"]}
        else:
            f = h["best_f"]
            counts = [int(np.sum(h["branch"] == k)) for k in range(3)]
            if t == 0:
                note = f"Khởi tạo {N} cá voi ngẫu nhiên; con mồi X* là cá voi tốt nhất."
            else:
                phase = ("a ≥ 1 nên |A| có thể ≥ 1: còn nhánh khám phá (bám cá voi ngẫu nhiên)."
                         if h["a"] >= 1 else
                         "a < 1 nên luôn có |A| < 1: chỉ còn bao vây và xoắn ốc (khai thác).")
                note = (f"a = {h['a']:.3f}. Bao vây: {counts[0]}, khám phá: {counts[1]}, "
                        f"xoắn ốc: {counts[2]}. {phase}")
            frame = {"X": _r(h["X"]), "best": _r(h["best"]), "f": f,
                     "branch": h["branch"].astype(int).tolist(), "target": _r(h["target"]),
                     "a": h["a"], "counts": counts}
        if prev_f is not None and f < prev_f:
            note += " Tìm được nghiệm tốt nhất mới!"
        frame["note"] = note
        frames.append(frame)
        prev_f = f

    return {"frames": frames, "curve": [frames[0]["f"]] + [float(v) for v in curve],
            "best_f": float(best_f)}


# ---------------------------------------------------------------------------
# Giao diện
# ---------------------------------------------------------------------------

st.set_page_config(page_title="PSO & WOA — Mô phỏng trực quan", layout="wide")
st.markdown("""
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 0.5rem; }
h1 { font-size: 1.7rem !important; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Thiết lập")
    algo_label = st.radio("Thuật toán", ["PSO — Tối ưu bầy đàn", "WOA — Tối ưu cá voi"])
    algo = "pso" if algo_label.startswith("PSO") else "woa"
    other = "woa" if algo == "pso" else "pso"

    func = st.selectbox("Hàm mục tiêu", list(FUNC_LABELS), format_func=FUNC_LABELS.get)
    shifted = st.checkbox(
        "Dời nghiệm tối ưu khỏi tâm", value=False,
        help="Các hàm chuẩn đều có tối ưu tại gốc toạ độ hoặc trên đường chéo x1 = x2. "
             "Bật tuỳ chọn này để xem thuật toán có bị 'thiên lệch về tâm' hay không.")

    N = st.slider("Kích thước quần thể N", 5, 60, 20, step=5)
    T = st.slider("Số vòng lặp T", 10, 1000, 500, step=10)
    if BENCHMARKS[func].fixed_dim:
        D = 2
        st.slider("Số chiều D", 2, 50, 2, disabled=True,
                  help="F16 Six-hump camel chỉ định nghĩa cho 2 chiều.")
    else:
        D = st.slider("Số chiều D", 2, 50, 2, step=1,
                      help="Với D > 2, canvas vẽ hình chiếu lên (x1, x2); ảnh nền là lát cắt "
                           "của hàm qua nghiệm tối ưu.")
    seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=2026))

    with st.expander("Tham số thuật toán"):
        st.caption("PSO")
        w = st.slider("Quán tính w", 0.1, 1.0, 0.7, step=0.05)
        c1 = st.slider("Hệ số nhận thức c1", 0.0, 3.0, 1.5, step=0.1)
        c2 = st.slider("Hệ số xã hội c2", 0.0, 3.0, 1.5, step=0.1)
        vmax_ratio = st.slider("v_max / (ub − lb)", 0.02, 0.5, 0.1, step=0.02)
        st.caption("WOA")
        b = st.slider("Hằng số xoắn ốc b", 0.2, 3.0, 1.0, step=0.1)

    st.subheader("Hiển thị")
    show_guides = st.checkbox(
        "Hướng di chuyển" if algo == "pso" else "Đường nối tới mục tiêu (X* / X_rand)",
        value=True)
    show_extra = st.checkbox("pBest của từng hạt" if algo == "pso"
                             else "Vệt đường đi (5 vòng gần nhất)", value=True)
    compare = st.checkbox(f"So sánh đường hội tụ với {ALGO_NAMES[other]}", value=True)

pso_params = (("w", w), ("c1", c1), ("c2", c2), ("vmax_ratio", vmax_ratio))
woa_params = (("b", b),)
params_of = {"pso": pso_params, "woa": woa_params}

g, lb, ub, x_opt, f_opt = make_problem(func, shifted, D)
sim = simulate(algo, func, shifted, N, T, seed, params_of[algo], D)
other_sim = (simulate(other, func, shifted, N, T, seed, params_of[other], D)
             if compare else None)

st.title(f"{ALGO_NAMES[algo]} trên hàm {FUNC_LABELS[func].split(' (')[0]}"
         + f", D = {D}" + (" (đã dời tối ưu)" if shifted else ""))
if D > 2:
    st.caption(f"Không gian {D} chiều: canvas hiển thị hình chiếu lên (x1, x2); ảnh nền là "
               "lát cắt của hàm mục tiêu qua nghiệm tối ưu (x3..xD cố định tại x*).")

c = st.columns(4)
c[0].metric("Best f sau T vòng", f"{sim['best_f']:.4g}")
c[1].metric("f* (tối ưu thật)", f"{f_opt:.4g}")
c[2].metric("Số lần đánh giá hàm", f"{N * (T + 1):,}")
if other_sim:
    c[3].metric(f"Best f của {ALGO_NAMES[other]} (cùng seed)", f"{other_sim['best_f']:.4g}")

payload = {
    "algo": algo,
    "otherAlgo": ALGO_NAMES[other] if compare else None,
    "lb": lb[:2].tolist(), "ub": ub[:2].tolist(), "optimum": x_opt[:2].tolist(),
    "fOpt": f_opt, "T": T, "terrain": terrain_png(func, shifted, D),
    "frames": sim["frames"], "curve": sim["curve"],
    "otherCurve": other_sim["curve"] if other_sim else None,
    "showGuides": show_guides, "showExtra": show_extra,
    "branchNames": BRANCH_NAMES,
}
html = TEMPLATE.read_text(encoding="utf-8").replace(
    "__PAYLOAD__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
if hasattr(st, "iframe"):          # Streamlit mới: components.html đã bị khai tử
    st.iframe(html, height=690)
else:
    components.html(html, height=690, scrolling=False)

with st.expander("Công thức cập nhật của thuật toán đang xem"):
    if algo == "pso":
        st.latex(r"v_i \leftarrow w\,v_i + c_1 r_1 (pBest_i - x_i) + c_2 r_2 (gBest - x_i),"
                 r"\quad v_i \in [-v_{max}, v_{max}]")
        st.latex(r"x_i \leftarrow \mathrm{clip}(x_i + v_i,\ lb,\ ub)")
        st.markdown("Mỗi hạt bị kéo về hai phía: nơi tốt nhất **nó** từng thấy (pBest) và nơi "
                    "tốt nhất **cả bầy** từng thấy (gBest). `w` giữ quán tính, `v_max` giới hạn "
                    "bước nhảy.")
    else:
        st.latex(r"a = 2 - \tfrac{2t}{T},\quad A = 2ar_1 - a,\quad C = 2r_2,\quad "
                 r"p, r_1, r_2 \sim U[0,1],\ l \sim U[-1,1]")
        st.latex(r"\text{bao vây } (p<0.5,|A|<1):\ X = X^* - A\,|C X^* - X|")
        st.latex(r"\text{khám phá } (p<0.5,|A|\ge 1):\ X = X_{rand} - A\,|C X_{rand} - X|")
        st.latex(r"\text{xoắn ốc } (p\ge 0.5):\ X = |X^* - X|\,e^{bl}\cos(2\pi l) + X^*")
        st.markdown("Vì A, C, l là **số vô hướng** cho mỗi cá voi (như mã gốc của tác giả), "
                    "bước 'xoắn ốc' trong 2D thực chất di chuyển trên một tia đi qua X*, "
                    "và số hạng `C·X*` khiến WOA không bất biến khi tịnh tiến bài toán. "
                    "Bật **Dời nghiệm tối ưu khỏi tâm** để thấy ảnh hưởng của điều này.")
