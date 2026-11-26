# Thí nghiệm nhiễu trọng số theo Fisher (perturb_exp.py v2): kết quả trên tập test

Câu hỏi: Fisher đường chéo có phản ánh mức quan trọng của trọng số với task cũ không? Sau khi huấn luyện EWC, ta thêm nhiễu Gaussian cùng chuẩn L2 vào trọng số, phân bổ đều (`uniform`), tỉ lệ nghịch với hạng Fisher (`inv_fisher`) hoặc tỉ lệ thuận (`fisher`, đối chứng), cùng ba chế độ kiểm soát nhóm F = 0 (`uniform_pos`, `inv_fisher_pos`, `zero_only`). Quy tắc quyết định R1–R4 nằm trong `decision_rules.md`, được chốt sau khi hiệu chỉnh trên tập validation và trước khi chạy trên tập test.

Hình: `figures_ewc/fig_main.png` (`uniform`, `inv_fisher`, `fisher`) và `figures_ewc/fig_supp.png` (`uniform_pos`, `inv_fisher_pos`, `zero_only`). Số liệu dạng máy đọc: `perturb_summary.json`.

## Chạy lại

Cần scipy. Mỗi seed mô hình một process, khoảng 17 phút/seed trên RTX 5070 Ti:

```
python perturb_exp.py --holdout test --method ewc --lam 30 --epochs 10 --lr 0.1 --n-tasks 10 --seeds 0 --noise-seeds 3 --norms 0 5 10 20 30 50 70 100
python perturb_exp.py --holdout test --method ewc --lam 30 --epochs 10 --lr 0.1 --n-tasks 10 --seeds 1 --noise-seeds 3 --norms 0 5 10 20 30 50 70 100
python perturb_exp.py --holdout test --method ewc --lam 30 --epochs 10 --lr 0.1 --n-tasks 10 --seeds 2 --noise-seeds 3 --norms 0 5 10 20 30 50 70 100
python analyze_test.py
```

`analyze_test.py` ghi `results/perturb_summary.md`, `results/perturb_summary.json` và hai hình trong `figures_ewc/`. Dòng kiểm tra chuẩn nhiễu thực tế ở cuối bảng cần file `noise_norms_seed*.json`, được ghi bằng một wrapper đo ‖ε‖ khi chạy (không có trong repo); thiếu file này thì dòng đó bị bỏ qua.

## Bảng kết quả

Cấu hình: permuted, ewc, λ=30, lr=0.1, 10 epoch, 10 task, seed mô hình [0, 1, 2], 3 seed nhiễu / mô hình. Mean ± std qua **n = 3 seed mô hình** (ddof=1); mỗi seed mô hình đã lấy trung bình qua các seed nhiễu và 9 task cũ. n = 3 là nhỏ: std rất kém ổn định.

Baseline (không nhiễu): 92.67 ± 0.88 % (theo seed: 92.03, 92.30, 93.68)

### (a) Độ chính xác trên task cũ (%), mean ± std qua seed mô hình

| norm | uniform | inv_fisher | fisher | uniform_pos | inv_fisher_pos | zero_only |
|---|---|---|---|---|---|---|
| 0 | 92.67 ± 0.88 | 92.67 ± 0.88 | 92.67 ± 0.88 | 92.67 ± 0.88 | 92.67 ± 0.88 | 92.67 ± 0.88 |
| 5 | 92.20 ± 0.94 | 92.63 ± 0.88 | 91.42 ± 0.99 | 92.07 ± 0.94 | 92.60 ± 0.88 | 92.67 ± 0.88 |
| 10 | 90.45 ± 1.07 | 92.52 ± 0.88 | 86.61 ± 1.31 | 89.87 ± 1.09 | 92.38 ± 0.90 | 92.66 ± 0.89 |
| 20 | 81.66 ± 1.76 | 92.02 ± 0.96 | 65.58 ± 2.44 | 78.67 ± 1.92 | 91.37 ± 1.01 | 92.65 ± 0.89 |
| 30 | 66.00 ± 2.81 | 91.04 ± 1.07 | 44.18 ± 2.57 | 60.42 ± 2.86 | 89.23 ± 1.23 | 92.61 ± 0.88 |
| 50 | 37.75 ± 2.53 | 86.77 ± 1.50 | 23.88 ± 1.31 | 32.90 ± 2.00 | 78.82 ± 1.77 | 92.44 ± 0.88 |
| 70 | 24.00 ± 1.04 | 77.42 ± 1.93 | 16.41 ± 0.69 | 20.95 ± 0.61 | 59.75 ± 1.92 | 92.03 ± 0.87 |
| 100 | 15.53 ± 0.54 | 55.68 ± 2.10 | 12.27 ± 0.86 | 14.01 ± 0.64 | 34.98 ± 1.02 | 90.67 ± 0.95 |

### (b) R1: inv_fisher − uniform (điểm %), hiệu theo seed mô hình

| norm | theo seed | mean ± std | 2·std | dùng cho luật | đạt |
|---|---|---|---|---|---|
| 0 | 0.00, 0.00, 0.00 | 0.00 ± 0.00 | 0.00 | không | ✗ |
| 5 | 0.49, 0.46, 0.36 | 0.44 ± 0.06 | 0.13 | không | ✓ |
| 10 | 2.22, 2.13, 1.85 | 2.07 ± 0.19 | 0.38 | có | ✓ |
| 20 | 10.31, 11.25, 9.52 | 10.36 ± 0.87 | 1.73 | có | ✓ |
| 30 | 24.15, 27.30, 23.66 | 25.04 ± 1.97 | 3.95 | có | ✓ |
| 50 | 47.59, 50.60, 48.85 | 49.01 ± 1.51 | 3.01 | có | ✓ |
| 70 | 53.43, 52.52, 54.30 | 53.42 ± 0.89 | 1.78 | có | ✓ |
| 100 | 41.61, 37.59, 41.26 | 40.15 ± 2.23 | 4.46 | không | ✓ |

**R1: ĐẠT**

### (b) R2: inv_fisher_pos − uniform_pos (điểm %), hiệu theo seed mô hình

| norm | theo seed | mean ± std | 2·std | dùng cho luật | đạt |
|---|---|---|---|---|---|
| 0 | 0.00, 0.00, 0.00 | 0.00 ± 0.00 | 0.00 | không | ✗ |
| 5 | 0.60, 0.53, 0.46 | 0.53 ± 0.07 | 0.14 | không | ✓ |
| 10 | 2.64, 2.58, 2.29 | 2.51 ± 0.18 | 0.37 | có | ✓ |
| 20 | 12.45, 13.82, 11.82 | 12.70 ± 1.02 | 2.04 | có | ✓ |
| 30 | 27.68, 30.98, 27.77 | 28.81 ± 1.88 | 3.77 | có | ✓ |
| 50 | 45.22, 46.33, 46.21 | 45.92 ± 0.61 | 1.22 | có | ✓ |
| 70 | 39.77, 37.19, 39.43 | 38.80 ± 1.40 | 2.80 | có | ✓ |
| 100 | 22.45, 19.44, 21.01 | 20.97 ± 1.51 | 3.01 | không | ✓ |

**R2: ĐẠT**

### R3: zero_only so với uniform_pos ở norm 100

Giảm so với baseline: zero_only 2.00 điểm % (ngưỡng < 5), uniform_pos 78.66 điểm % (ngưỡng > 50). **R3: ĐẠT**

### R4: thứ tự inv_fisher > uniform > fisher

| norm | inv_fisher | uniform | fisher | đạt |
|---|---|---|---|---|
| 10 | 92.52 | 90.45 | 86.61 | ✓ |
| 20 | 92.02 | 81.66 | 65.58 | ✓ |
| 30 | 91.04 | 66.00 | 44.18 | ✓ |
| 50 | 86.77 | 37.75 | 23.88 | ✓ |

**R4: ĐẠT**

### (e) Tỉ lệ F == 0 (trung bình qua 3 seed × 9 task cũ)

| tham số | weight | bias |
|---|---|---|
| lớp 1 | 28.57% | 0.02% |
| lớp 3 | 0.20% | 0.07% |
| lớp 5 | 0.07% | 0.00% |

Toàn bộ tham số: 18.79%

### Kiểm tra

- Norm 0 = baseline cho mọi seed × mode × seed nhiễu: đúng (bằng tuyệt đối), max |chênh| = 0.00e+00
- Chuẩn nhiễu thực tế giữa các mode: max chênh tương đối = 1.07e-05; so với norm mục tiêu: 1.09e-05 (sai số float32 khi lưu θ*+ε)

## Hạn chế

1. Chỉ có n = 3 seed mô hình, nên std ước lượng rất kém ổn định.
2. Fisher đường chéo được ước lượng từ 1000 ảnh của mỗi task cũ.
3. Ngưỡng "lớn hơn 2 lần std" trong R1–R2 là một quy ước, không phải kiểm định thống kê.
