# Phân tích sai lệch giữa thực nghiệm A và số liệu trong đề cương

Kết quả 30 lần chạy (seed 2026..2055), cài đặt đúng tham số đề cương, **không chỉnh tham số**:

| Mã | Cấu hình | Mean (30 lần) | Median | Best | Tham chiếu | Đánh giá |
|---|---|---|---|---|---|---|
| A1 | PSO, Ackley [-5,5], D=2, T=100, tol=1e-7 | 3.88e-07 | – | 5.10e-08 | ~6.42e-7 | khớp bậc độ lớn |
| A2 | WOA, F16, D=2, T=500 | -1.0316 | – | -1.0316 | -1.0316 | khớp |
| A3 | WOA, Sphere, D=30, T=500 | 2.60e-81 | 1.60e-86 | 1.01e-91 | ~4.16e-37 | **lệch ~44 bậc** (tốt hơn) |
| A4 | PSO, Sphere, D=30, T=500, v_max=20 | 1.33e-04 | 2.24e-07 | 6.38e-09 | ~0.55 | **lệch ~4 bậc** (tốt hơn) |

Ghi chú A1: với `tol=1e-7` mà mean vẫn > 1e-7 là bình thường. Một số lần chạy chưa
xuống dưới tol khi hết 100 vòng (worst = 1.59e-6), nên kéo trung bình lên.

## Chẩn đoán

Script `docs/chan_doan_A3_A4.py` cài lại PSO/WOA dạng tối giản và thay đổi từng chi tiết
cài đặt một (cùng 30 seed). Biến thể "cài đặt hiện tại" cho đúng số liệu của code chính,
nên script là phép đối chứng hợp lệ.

### A4 (PSO, Sphere)

| Biến thể | Mean | Median |
|---|---|---|
| Cài đặt hiện tại (r1, r2 theo từng chiều, v0 ngẫu nhiên) | 1.33e-04 | 2.24e-07 |
| v0 = 0 | 1.32e-05 | 7.45e-07 |
| Biên kiểu phạt (không kẹp) | 8.78e-04 | 1.06e-06 |
| r1, r2 vô hướng theo từng hạt | 1.46e+03 | 1.34e+03 |
| w = 0.9 | 4.60e+02 | 4.21e+02 |
| **T = 200** | **6.21e-01** | 1.92e-01 |
| T = 100 | 2.07e+01 | 1.97e+01 |

Cách khởi tạo vận tốc và cách xử lý biên không giải thích được độ lệch. Khi PSO đã hội tụ
thì kết quả giảm khoảng 1 bậc mỗi 30–50 vòng, nên con số rất nhạy với số vòng lặp. Con số
~0.55 trùng với khoảng **T ≈ 200 vòng** khi giữ nguyên mọi tham số khác. Giả thuyết hợp lý
nhất: số liệu đề cương lấy từ một lần chạy với ít vòng lặp hơn 500, hoặc từ một lần chạy
đơn lẻ không may. Nếu dùng r1, r2 vô hướng theo hạt hoặc w lớn hơn thì kết quả tệ hơn nhiều
so với 0.55, nên các khả năng đó bị loại.

### A3 (WOA, Sphere)

| Biến thể | Mean | Median |
|---|---|---|
| Cài đặt hiện tại (A, C vô hướng cho mỗi cá voi, l ∈ [-1, 1]) | 2.60e-81 | 1.60e-86 |
| l ∈ [a2, 1] như mã MATLAB gốc của tác giả | 5.50e-83 | 1.16e-87 |
| A, C là vector theo từng chiều | 1.17e-27 | 8.95e-29 |
| **T = 250** | **1.49e-40** | 4.08e-42 |

- Trên Sphere, WOA hội tụ theo cấp số nhân (đường thẳng trên thang log, xem
  `results/figures/hoi_tu_sphere.png`), mỗi vòng giảm khoảng 0.16 bậc. Vì vậy chỉ một khác
  biệt nhỏ về số vòng lặp hay chi tiết cài đặt cũng làm kết quả lệch hàng chục bậc.
- Chi tiết quan trọng nhất là **A, C vô hướng hay vector**. Bài báo gốc viết A, C dạng
  vector, nhưng mã MATLAB của tác giả lại rút r1, r2 một lần cho mỗi cá voi. Cài đặt theo
  vector chỉ cho khoảng 1e-28, còn cài đặt vô hướng (đang dùng) cho khoảng 1e-81. Giá trị
  1.41e-30 trong bảng của bài báo gốc gần với dạng vector hơn.
- Số ~4.16e-37 của đề cương nằm giữa hai cách cài đặt này, và gần với kết quả T ≈ 250 vòng.
  Giống A4, có thể số liệu đề cương được tạo với ít vòng lặp hơn 500.

### Kết luận cho báo cáo

1. Hai sai lệch đều theo hướng **tốt hơn** đề cương và không do lỗi cài đặt: test kiểm tra
   biên, tính đơn điệu của curve và tái lập theo seed đều qua, và A1, A2 khớp.
2. Cả A3 và A4 đều khớp đề cương nếu số vòng lặp khoảng 200–250 thay vì 500. Nên kiểm tra
   lại số vòng lặp thực tế đã dùng khi tạo số liệu đề cương.
3. Trên các hàm hội tụ theo cấp số nhân như Sphere, giá trị cuối rất nhạy với số vòng lặp
   và chi tiết cài đặt (A vô hướng hay vector). Vì vậy báo cáo nên trình bày mean ± std và
   median của 30 lần chạy thay vì một lần chạy đơn lẻ.
