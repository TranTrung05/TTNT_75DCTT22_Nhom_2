# Thực nghiệm D: thiên lệch về tâm của WOA

## Vấn đề

Cả 6 hàm của thực nghiệm B đều có nghiệm tối ưu ở vị trí "đặc biệt":

| Hàm | Nghiệm tối ưu |
|---|---|
| Sphere, Rastrigin, Ackley, Griewank | gốc toạ độ x = (0, …, 0) |
| Rosenbrock | x = (1, …, 1), trên đường chéo |
| Schwefel 2.26 | x = (420.97, …, 420.97), trên đường chéo |

Thuật toán nào bị kéo về gốc toạ độ hoặc về đường chéo (mọi toạ độ bằng nhau) sẽ được lợi
trên các hàm này, dù khả năng tìm kiếm thực sự không tốt hơn. Hiện tượng này được gọi là
*center bias*.

WOA có hai đặc điểm dẫn tới thiên lệch đó:

1. **Số hạng `C·X*` (và `C·X_rand`)** trong `D = |C·X* − X|` nhân toạ độ tuyệt đối với
   C ∈ [0, 2]. Kết quả phụ thuộc vào vị trí của gốc toạ độ, nên khi tịnh tiến bài toán thì
   WOA không cho kết quả như cũ. PSO chỉ dùng hiệu `pBest − x` và `gBest − x`, nên kết quả
   không đổi khi tịnh tiến (chỉ trừ ảnh hưởng của biên).
2. **A, C, l là số vô hướng cho mỗi cá voi** (giống mã gốc của tác giả), nên mọi chiều bị
   co giãn cùng một tỉ lệ. Bước "xoắn ốc" `X* + |X* − X|·e^{bl}·cos(2πl)` thực chất di
   chuyển trên một tia đi qua X* (có thể xem trực quan trong app `streamlit run app.py`).

## Thiết kế thực nghiệm D

Thực nghiệm D giống hệt thực nghiệm B: cùng 6 hàm, D = 30, N = 30, T = 500, 30 lần chạy,
cùng dãy seed 2026–2055, cùng `v_max = 0.1·(ub − lb)` cho PSO, và cùng số lần đánh giá hàm.
Khác biệt duy nhất là **nghiệm tối ưu bị dời** (`src/benchmarks.py`, các hàm `*_shift`):

- Sphere, Rosenbrock, Rastrigin, Ackley, Griewank: `g(x) = f(x − o)`, trong đó
  `o_i ∈ [−0.4·h, 0.4·h]` với h là nửa độ rộng miền. Vector o sinh từ seed cố định 777, và
  mỗi chiều nhận một giá trị khác nhau.
- Schwefel: nghiệm tối ưu đã ở sát biên nên không tịnh tiến được. Thay vào đó, hàm đảo dấu
  ngẫu nhiên từng chiều: `g(x) = f(s ⊙ x)` với `s_i ∈ {−1, +1}`. Nghiệm tối ưu vì vậy không
  còn nằm trên đường chéo.

Giá trị tối ưu f* và độ khó của hàm không thay đổi; test `test_shifted_optimum_moved_off_center`
kiểm tra điều này.

## Kết quả (Mean ± Std của 30 lần chạy, Wilcoxon theo góc nhìn WOA so với PSO)

| Hàm | B: PSO | B: WOA | B | D: PSO | D: WOA | D |
|---|---|---|---|---|---|---|
| Sphere | 1.33e-04 | 2.60e-81 | + | 1.27e-04 | 9.04e+03 | − |
| Rosenbrock | 5.17e+01 | 1.32e+01 | + | 6.17e+01 | 4.52e+06 | − |
| Rastrigin | 4.40e+01 | 0 | + | 6.82e+01 | 2.17e+02 | − |
| Ackley | 2.14e+00 | 3.40e-15 | + | 2.54e+00 | 1.61e+01 | − |
| Griewank | 3.80e-02 | 0 | + | 5.01e-02 | 8.24e+01 | − |
| Schwefel | 6.23e+03 | 7.94e+01 | + | 6.09e+03 | 7.40e+03 | − |

(`+` là WOA tốt hơn có ý nghĩa thống kê, `−` là WOA kém hơn; mọi p < 4e-6.) Chi tiết xem
`results/summary.md`, `results/wilcoxon.csv` và các hình `results/figures/*_D_*_shift_D30.png`.

## Nhận xét

- **PSO giữ nguyên bậc độ lớn** giữa B và D. Sphere, Ackley, Griewank và Schwefel gần như
  không đổi; riêng Rastrigin tăng từ 44 lên 68, vì cấu trúc hố quanh nghiệm mới bị biên
  cắt khác đi. Điều này phù hợp với tính chất PSO cho kết quả không đổi khi tịnh tiến bài
  toán (chỉ trừ ảnh hưởng của biên).
- **WOA sụp đổ** khi nghiệm tối ưu bị dời: trên Sphere, kết quả từ 1e-81 tăng lên khoảng
  9e3; trên Rosenbrock, từ 13 tăng lên 4.5e6. Trên Ackley, kết quả khoảng 16, gần với mức
  "phẳng" của hàm (≈ 20). Như vậy WOA không tìm được vùng chứa nghiệm.
- Kết luận của thực nghiệm B ("WOA vượt trội trên cả 6 hàm") **chỉ đúng khi nghiệm tối ưu
  nằm ở tâm hoặc đường chéo**, nên không phản ánh khả năng tối ưu tổng quát. Trên bài toán
  mà nghiệm tối ưu nằm ở vị trí bất kỳ, PSO tốt hơn WOA trên cả 6 hàm.
- Đây cũng là lý do các bộ benchmark hiện đại (CEC 2005 trở đi) luôn dời và xoay hàm
  trước khi so sánh các thuật toán.

## Gợi ý trình bày trong báo cáo

Trình bày B và D cạnh nhau như bảng trên, rồi kết luận rằng **so sánh thuật toán tối ưu
cần dùng hàm đã dời tối ưu**. Nếu chỉ dùng hàm chuẩn có nghiệm ở gốc toạ độ, các thuật
toán thiên lệch về tâm như WOA sẽ được đánh giá cao hơn thực tế rất nhiều.
