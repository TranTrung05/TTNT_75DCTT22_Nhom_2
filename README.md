# So sánh PSO và WOA trên các hàm benchmark

Đồ án môn **Trí tuệ nhân tạo**. Project cài đặt hai thuật toán tối ưu bầy đàn rồi so sánh
chúng trên các hàm benchmark chuẩn:

- **PSO**: Particle Swarm Optimization (tối ưu bầy đàn)
- **WOA**: Whale Optimization Algorithm (Mirjalili & Lewis, 2016)

Mọi kết quả (số liệu, thống kê, kiểm định Wilcoxon, hình vẽ) đều tái lập được bằng một lệnh
`python main.py`.

## 1. Yêu cầu môi trường

- Python **≥ 3.10**
- Thư viện: `numpy`, `pandas`, `scipy`, `matplotlib`, `pytest` (xem `requirements.txt`)

## 2. Cài đặt

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Cách chạy

| Lệnh | Ý nghĩa |
|---|---|
| `python main.py` | Chạy thực nghiệm A + B + D (30 lần/cấu hình), thống kê, vẽ hình |
| `python main.py --exp A` | Chỉ thực nghiệm A (tái lập số liệu đề cương) |
| `python main.py --exp B` | Chỉ thực nghiệm B (so sánh PSO và WOA) |
| `python main.py --exp C` | Chỉ thực nghiệm C (ảnh hưởng số chiều D = 10, 30, 50) |
| `python main.py --exp D` | Chỉ thực nghiệm D (B với nghiệm tối ưu bị dời khỏi tâm) |
| `python main.py --exp all` | A + B + C + D |
| `python main.py --runs 50` | Đổi số lần chạy độc lập |
| `python main.py --quick` | Kiểm tra nhanh: 5 lần chạy, T = 100 |
| `python main.py --out ket_qua` | Ghi kết quả vào thư mục khác (mặc định `results/`) |

**App mô phỏng trực quan.** Cách nhanh nhất là dùng script chạy sẵn. Lần đầu, script tự tạo
`.venv` và cài thư viện; các lần sau mở app ngay:

| Hệ điều hành | Lệnh |
|---|---|
| Windows | nháy đúp `run_app.bat`, hoặc gõ `run_app.bat` trong cmd / PowerShell |
| Linux / macOS / Git Bash | `./run_app.sh` |

Có thể truyền thêm tham số cho Streamlit, ví dụ `run_app.bat --server.port 8600`. Nếu đã
có sẵn môi trường thì chạy trực tiếp `streamlit run app.py`.

App chạy PSO hoặc WOA trên một hàm 2 chiều và phát lại từng vòng lặp trên bản đồ địa hình:
hạt / cá voi di chuyển, pBest, gBest / con mồi X*, nhánh của WOA (bao vây, khám phá, xoắn
ốc), đường hội tụ so với thuật toán còn lại (cùng seed). Tuỳ chọn **Dời nghiệm tối ưu khỏi
tâm** dịch nghiệm tối ưu ra khỏi gốc toạ độ / đường chéo để kiểm tra thiên lệch về tâm.

Thời gian tham khảo trên laptop: `python main.py` khoảng 1 phút, `--quick` khoảng 5 giây.

> Mỗi lần chạy sẽ ghi đè `summary.*` và `wilcoxon.csv` trong thư mục `--out` bằng kết quả
> của các thực nghiệm vừa chạy. Muốn giữ kết quả C riêng thì dùng `--exp C --out results_C`.

## 4. Cấu trúc thư mục

```
.
├── main.py                 # điểm chạy duy nhất (CLI)
├── app.py                  # app mô phỏng trực quan (streamlit run app.py)
├── run_app.bat / run_app.sh  # script chạy app (tự tạo .venv, cài thư viện)
├── ui/simulator.html       # hoạt ảnh canvas dùng trong app.py
├── requirements.txt
├── pytest.ini
├── src/
│   ├── pso.py              # thuật toán PSO
│   ├── woa.py              # thuật toán WOA (3 cơ chế)
│   ├── benchmarks.py       # các hàm mục tiêu + metadata
│   └── utils.py            # seed, biên, đo thời gian, lưu CSV, đường dẫn
├── experiments/
│   ├── config.py           # TOÀN BỘ cấu hình thực nghiệm ở một chỗ
│   ├── run_experiments.py  # chạy và lưu kết quả thô
│   ├── statistics.py       # thống kê + kiểm định Wilcoxon
│   └── plots.py            # đường hội tụ + boxplot
├── results/                # sinh tự động
├── docs/
│   ├── phan_tich_sai_lech.md   # phân tích độ lệch A3/A4 so với đề cương
│   ├── thien_lech_ve_tam.md    # thực nghiệm D: thiên lệch về tâm của WOA
│   └── chan_doan_A3_A4.py      # script chẩn đoán đi kèm
└── tests/                  # test pytest
```

Mọi đường dẫn đều tính tương đối từ thư mục gốc của project (`pathlib`), nên có thể chạy
project ở bất kỳ vị trí nào.

## 5. Giao diện thuật toán

```python
from src.pso import pso
from src.woa import woa
from src.benchmarks import sphere

best_x, best_f, curve = pso(sphere, dim=10, bounds=(-100, 100), N=30, T=300, seed=1)
best_x, best_f, curve = woa(sphere, dim=10, bounds=(-100, 100), N=30, T=300, seed=1)
```

- `bounds = (lb, ub)`: mỗi phần tử là số vô hướng hoặc mảng theo từng chiều.
- `curve`: list độ dài đúng bằng `T`, chứa best fitness sau mỗi vòng lặp. Nếu dừng sớm thì
  các vòng còn lại được bù bằng giá trị cuối cùng.
- PSO: `w=0.7, c1=1.5, c2=1.5, v_max=0.5`, có thêm `tol` và `patience` để dừng sớm.
- WOA: `b=1`, cũng hỗ trợ `tol` và `patience`.
- Số ngẫu nhiên chỉ sinh từ `np.random.default_rng(seed)`, không dùng trạng thái toàn cục.

## 6. Hàm benchmark

| Hàm | Miền | D mặc định | f* | Loại |
|---|---|---|---|---|
| Sphere (F1) | [-100, 100] | 30 | 0 | đơn đỉnh |
| Rosenbrock | [-30, 30] | 30 | 0 | đơn đỉnh |
| Rastrigin | [-5.12, 5.12] | 30 | 0 | đa đỉnh |
| Ackley | [-32, 32] (A1 dùng [-5, 5]) | 30 | 0 | đa đỉnh |
| Griewank | [-600, 600] | 30 | 0 | đa đỉnh |
| Schwefel 2.26 (dạng dịch) | [-500, 500] | 30 | ≈ 0 | đa đỉnh |
| F16 Six-hump camel | [-5, 5] | 2 (cố định) | -1.0316285 | đa đỉnh |

Mỗi hàm trừ F16 có thêm bản **`<tên>_shift`** (dùng trong thực nghiệm D) với nghiệm tối ưu
bị dời khỏi gốc toạ độ / đường chéo, f* giữ nguyên. Xem mục 11.

## 7. Cấu hình thực nghiệm

Mọi cấu hình nằm trong `experiments/config.py`. Mỗi cấu hình chạy **30 lần độc lập**.

**Thực nghiệm A: tái lập số liệu đề cương**

| Mã | Thuật toán | Hàm | D | N | T | Ghi chú | Tham chiếu |
|---|---|---|---|---|---|---|---|
| A1 | PSO | Ackley [-5,5] | 2 | 30 | 100 | tol=1e-7, v_max=0.5 | ~6.42e-7 |
| A2 | WOA | F16 | 2 | 30 | 500 | b=1 | -1.0316 |
| A3 | WOA | Sphere | 30 | 30 | 500 | b=1 | ~4.16e-37 |
| A4 | PSO | Sphere | 30 | 30 | 500 | v_max=20 | ~0.55 |

**Thực nghiệm B: so sánh PSO và WOA trong cùng điều kiện**

- 6 hàm: Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Schwefel.
- D = 30, N = 30, T = 500. Hai thuật toán có cùng số lần đánh giá hàm: N·(T+1) = 15 030.
- PSO dùng `v_max = 0.1·(ub − lb)` của từng hàm (xem mục 10).

**Thực nghiệm C (tuỳ chọn, `--exp C`): ảnh hưởng của số chiều.** Giống B nhưng với D = 10, 30, 50.

**Thực nghiệm D: dời nghiệm tối ưu khỏi tâm.** Giống hệt B (cùng D, N, T, seed, v_max)
nhưng dùng 6 hàm `*_shift`. Mục đích là kiểm tra kết quả của B có phụ thuộc vào việc nghiệm
tối ưu nằm ở gốc toạ độ hay không.

## 8. Các file kết quả (`results/`)

| File | Nội dung |
|---|---|
| `raw/<exp>_<algo>_<func>_D<d>.csv` | Mỗi dòng là một lần chạy: `exp, algo, func, dim, run, seed, best_f, time_s, best_x` (`best_x` là các số cách nhau bởi dấu cách) |
| `curves/<exp>_<algo>_<func>_D<d>.csv` | Ma trận 30 × T các đường hội tụ (cột `run`, `iter_1..iter_T`). Không commit vì nặng, sinh lại được |
| `summary.csv`, `summary.md` | Best / Mean / Std / Worst / Mean time (s) theo (thực nghiệm, thuật toán, hàm, D). Bảng `.md` ghi số dạng khoa học để dán thẳng vào báo cáo |
| `wilcoxon.csv` | Kiểm định Wilcoxon signed-rank PSO và WOA cho từng hàm ở B, D (và C nếu có chạy): p-value, kết luận, bên thắng |
| `figures/hoi_tu_pso.png` | Đường hội tụ A1 (PSO, Ackley) |
| `figures/hoi_tu_woa.png` | Đường hội tụ A2 (WOA, F16) |
| `figures/hoi_tu_sphere.png` | Đường hội tụ A3 + A4 (WOA và PSO trên Sphere) |
| `figures/hoi_tu_<exp>_<func>_D<d>.png` | Hội tụ trung bình 30 lần, PSO và WOA trên cùng hình |
| `figures/boxplot_<exp>_<func>_D<d>.png` | Boxplot best_f của PSO và WOA |
| `figures/so_chieu_C_<func>.png` | (C) best_f trung bình theo D |

Hình lưu dạng PNG ở 150 dpi. Trục y dùng thang log khi mọi giá trị đều dương. Khi có giá trị
bằng 0 (ví dụ WOA đạt đúng 0 trên Rastrigin, Griewank) hoặc giá trị âm (F16), trục y dùng
thang tuyến tính.

**Cách đọc `wilcoxon.csv`.** Kết luận viết theo góc nhìn **WOA so với PSO** ở mức α = 0.05:

- `+`: WOA tốt hơn PSO có ý nghĩa thống kê
- `−`: WOA kém hơn PSO có ý nghĩa thống kê
- `≈`: không khác biệt có ý nghĩa

Kết quả được ghép cặp theo seed. Nếu mọi hiệu bằng 0 (scipy sẽ báo lỗi) thì ghi `≈` với
p = 1. Bên thắng xác định theo dấu trung vị của hiệu `PSO − WOA`.

> Với `--quick` (5 lần chạy), p-value nhỏ nhất mà kiểm định Wilcoxon chính xác có thể đạt
> là 2/2⁵ = 0.0625 > 0.05, nên mọi kết luận đều là `≈`. Muốn kết luận có ý nghĩa thì cần
> chạy đủ 30 lần.

## 9. Chạy test

```bash
pytest
```

Các test kiểm tra:
- mỗi hàm benchmark trả đúng f* tại điểm tối ưu; F16 tại (0.0898, −0.7126) ≈ −1.0316;
- cùng seed cho kết quả giống hệt nhau;
- mọi vị trí luôn nằm trong biên (bounds vô hướng và theo từng chiều);
- PSO và WOA trên Sphere (D=10, N=30, T=300) đều cho best_f < 1e-3;
- `curve` có độ dài T và không tăng; dừng sớm (`tol`, `patience`) hoạt động đúng;
- kiểm định Wilcoxon xử lý đúng trường hợp hai mảng giống hệt nhau.

## 10. Các lựa chọn cài đặt

- **v_max theo miền (B, C):** PSO dùng `v_max = 0.1·(ub − lb)`, ví dụ Sphere là 20, Rastrigin
  là 1.024, Griewank là 120. Nếu dùng chung `v_max = 0.5` cho mọi hàm thì PSO gần như không
  di chuyển được trên các miền rộng như [-600, 600], và phép so sánh sẽ bất lợi cho PSO.
  Hệ số 0.1 là lựa chọn phổ biến trong tài liệu. Riêng A1 và A4 giữ đúng v_max của đề cương.
- **Schwefel 2.26 dạng dịch:** `f(x) = 418.9829·D − Σ xᵢ·sin(√|xᵢ|)`, để f* ≈ 0 thay vì
  −418.9829·D. Nhờ vậy có thể so sánh và vẽ thang log như các hàm khác. Vì hằng số được làm
  tròn đến 4 chữ số thập phân, giá trị tại điểm tối ưu xᵢ ≈ 420.9687 là khoảng 1.27e-5·D,
  không đúng bằng 0.
- **Seed:** lần chạy thứ k (k = 0, 1, …, 29) dùng seed = 2026 + k, tức seed 2026 đến 2055.
  PSO và WOA dùng **cùng dãy seed**, và kiểm định Wilcoxon ghép cặp theo seed.
- **Xử lý biên:** vị trí vượt biên được kẹp về biên gần nhất (`np.clip`) trước khi đánh giá.
- **PSO:** r1, r2 rút ngẫu nhiên theo từng hạt và từng chiều. Vận tốc khởi tạo đều trong
  [−v_max, v_max].
- **WOA:** A, C và l là vô hướng cho mỗi cá voi ở mỗi vòng lặp (r1, r2 rút một lần cho mỗi
  cá voi), giống mã MATLAB gốc của tác giả. `a = 2 − 2t/T` giảm tuyến tính từ 2 về 0;
  `l ~ U[−1, 1]`; `p ~ U[0, 1]`.
- **Ngân sách đánh giá:** cả hai thuật toán đánh giá N cá thể lúc khởi tạo và N cá thể mỗi
  vòng, tổng cộng N·(T+1) lần.
- **Std** trong bảng tóm tắt là độ lệch chuẩn mẫu (ddof = 1).

## 11. Ghi chú về kết quả thực nghiệm A

A1 và A2 khớp với đề cương. A3 và A4 cho kết quả **tốt hơn** đề cương nhiều bậc độ lớn.
Phân tích chi tiết và script chẩn đoán nằm trong
[`docs/phan_tich_sai_lech.md`](docs/phan_tich_sai_lech.md). Tóm tắt: không phát hiện lỗi
cài đặt; cả hai con số tham chiếu đều khớp nếu số vòng lặp khoảng 200–250 thay vì 500.

## 12. Thực nghiệm D: kết quả của B phụ thuộc vào vị trí nghiệm tối ưu

| | Sphere | Rosenbrock | Rastrigin | Ackley | Griewank | Schwefel |
|---|---|---|---|---|---|---|
| **B** (tối ưu ở tâm / đường chéo) | WOA | WOA | WOA | WOA | WOA | WOA |
| **D** (tối ưu bị dời) | PSO | PSO | PSO | PSO | PSO | PSO |

(Bên thắng có ý nghĩa thống kê theo Wilcoxon, α = 0.05, 30 lần chạy.) Khi nghiệm tối ưu bị
dời, PSO giữ nguyên bậc độ lớn của kết quả, còn WOA sụp đổ (ví dụ Sphere: 2.6e-81 thành
9.0e3). Nguyên nhân là số hạng `C·X*` và việc A, C là số vô hướng khiến WOA bị kéo về gốc
toạ độ và đường chéo. Phân tích đầy đủ nằm trong
[`docs/thien_lech_ve_tam.md`](docs/thien_lech_ve_tam.md). App `streamlit run app.py` (tuỳ
chọn **Dời nghiệm tối ưu khỏi tâm**) minh hoạ hiện tượng này trên bài toán 2D.
