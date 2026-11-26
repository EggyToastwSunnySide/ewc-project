# Quy tắc quyết định cho thí nghiệm nhiễu trọng số (chốt trước khi chạy test)

Ngày chốt: 2026-11-26, trước khi chạy `perturb_exp_v2.py --holdout test`. Không sửa sau khi xem kết quả test.

Ký hiệu: với mỗi seed mô hình s, acc_s(mode, c) là độ chính xác trung bình trên các task cũ 0..T−2, lấy trung bình thêm qua các seed nhiễu, ở chuẩn nhiễu c. Hiệu theo seed mô hình: d_s(A, B, c) = acc_s(A, c) − acc_s(B, c). Mean và std lấy qua các seed mô hình, std dùng ddof = 1.

- **R1.** Fisher chỉ được xem là được ủng hộ nếu, ở **mỗi** norm c ∈ {10, 20, 30, 50, 70}, mean qua các seed mô hình của d_s(`inv_fisher`, `uniform`, c) > 0 **và** lớn hơn 2 lần std qua các seed mô hình (ddof = 1) của d_s(`inv_fisher`, `uniform`, c).
- **R2.** Cùng phép kiểm tra như R1, áp dụng cho d_s(`inv_fisher_pos`, `uniform_pos`, c).
- **R3.** `zero_only` được xem là ảnh hưởng "ít hơn nhiều" so với `uniform_pos` nếu, ở norm 100, độ chính xác của `zero_only` giảm **dưới 5 điểm phần trăm** so với baseline (độ chính xác trước khi thêm nhiễu), trong khi `uniform_pos` giảm **hơn 50 điểm phần trăm**.
- **R4.** Kiểm tra thứ tự: mean độ chính xác thỏa `inv_fisher` > `uniform` > `fisher` ở **mỗi** norm c ∈ {10, 20, 30, 50}.

Ghi chú:

- Norm 5 được báo cáo nhưng không dùng cho R1–R2, vì tín hiệu quá nhỏ.
- Norm 100 không dùng cho R1–R2, vì có hiệu ứng sàn: ở norm này `uniform` đã gần mức đoán ngẫu nhiên.
- Chỉ có n = 3 seed mô hình, nên std ước lượng rất kém ổn định. Đạt R1–R2 với n = 3 là bằng chứng yếu, không phải kiểm định thống kê chặt chẽ.
