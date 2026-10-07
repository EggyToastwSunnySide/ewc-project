# EWC trên Permuted-MNIST / Split-MNIST

Tái hiện Elastic Weight Consolidation (Kirkpatrick et al., 2017, "Overcoming catastrophic forgetting in neural networks") bằng PyTorch. Đồ án môn học, nhóm 4 người.

So sánh 3 phương pháp khi học tuần tự nhiều task:

- `sgd`: không chống quên.
- `l2`: phạt khoảng cách tới tham số cũ, Fisher toàn 1.
- `ewc`: phạt có trọng số Fisher.

## Cài đặt

Python 3.10+.

```bash
pip install torch numpy matplotlib pytest
```

Bản thật của `get_tasks` cần thêm `torchvision`. Không file nào khác được import `torchvision`.

## Cấu trúc

Layout phẳng, không package. Các file import nhau kiểu `from common import ...`.

| File | Người phụ trách | Nội dung | Trạng thái |
| --- | --- | --- | --- |
| `common.py` | Kiệt | `DEVICE`, đường dẫn, kiểu dữ liệu, `make_model`, `mask_logits` | Xong |
| `data.py` | Quân | `get_tasks` (MNIST, split / permuted) | Stub |
| `metrics.py` | Quân | `avg_acc`, `forgetting` | Stub |
| `fisher.py` | Hưng | `compute_fisher`, `ones_fisher` | Stub |
| `ewc.py` | Kiệt | `snapshot`, `ewc_loss`, `train_sequential` | Stub |
| `eval.py` | Bình | `evaluate`, `save_result`, `load_results`, `plot_final_accuracy` | Stub |
| `fakes.py` | Kiệt | `fake_tasks`: dữ liệu giả cho test | Xong |
| `test_common.py` | Kiệt | Test riêng cho `common.py` | Xong |
| `test_interface.py` | | Test cho toàn bộ interface | Xong |

Stub không `raise NotImplementedError`. Mỗi stub trả giá trị giả đúng kiểu, shape, dtype và device, nên cả pipeline chạy hết trên dữ liệu giả. Docstring của từng hàm ghi spec thật cần làm theo. Chỗ cần viết được đánh dấu `# TODO(<tên>): real implementation`.

## Quy ước chung

- `x`: float32 `(B,1,28,28)`, giá trị trong [0,1]. `y`: int64 `(B,)`, nhãn gốc 0–9. `logits`: `(B,10)`.
- `Params = dict[str, Tensor]`, key theo `model.named_parameters()`: `"1.weight"(400,784)`, `"1.bias"(400,)`, `"3.weight"(400,400)`, `"3.bias"(400,)`, `"5.weight"(10,400)`, `"5.bias"(10,)`.
- `AccMatrix`: ma trận T×T, giá trị 0–1. `acc[t][j]` = accuracy task j sau khi học xong task t. Ô j>t cũng được đo.
- Batch nằm trên CPU. Model, Fisher và anchor nằm trên `DEVICE`.
- Không thêm, đổi tên hay xóa hàm công khai khi chưa báo cả nhóm. Các file khác phụ thuộc vào đúng các chữ ký này.

## Chạy kiểm thử

Test dùng dữ liệu giả từ `fake_tasks`: không tải MNIST, không cần mạng, không cần GPU.

Mở terminal **tại thư mục gốc của repo** (nơi có `common.py`), rồi:

```bash
pytest -q
```

Từ thư mục khác thì truyền đường dẫn: `pytest -q <đường dẫn repo>`. Notebook hoặc script ở thư mục khác phải `%cd` vào repo (hoặc thêm repo vào `sys.path`) trước khi `import common`. Trên Kaggle, copy code sang `/kaggle/working` (thư mục ghi được) rồi chạy `python -m pytest -q` ở đó.

### Các loại test

- `test_common.py`: test riêng cho `make_model` và `mask_logits`. Luôn phải pass.
- Test CONTRACT (`test_c1`–`test_c11` trong `test_interface.py`): chỉ kiểm "hình dạng" của mọi hàm, không kiểm giá trị đúng sai, nên pass được cả trên stub (ví dụ `ones_fisher` stub trả toàn 0 vẫn qua `test_c5`). Luôn phải pass. Ai đổi chữ ký hay shape thì test C của hàm đó đỏ.
- Test BEHAVIOR (`test_b1`–`test_b8`): kiểm giá trị thật. Của ai làm phần người đấy, fail cho tới khi viết xong hàm.

| Test CONTRACT | Hàm được kiểm | Kiểm tra gì |
| --- | --- | --- |
| `test_c1` | `make_model` | Đầu ra `(4,10)`; tên và shape 6 tham số đúng quy ước |
| `test_c2` | `mask_logits` | Đầu ra cùng shape với đầu vào, kiểu số thực |
| `test_c3` (2 case: split, permuted) | `get_tasks` | Số task và `task_classes` đúng; `x` shape `(B,1,28,28)`, float32, trong [0,1]; `y` shape `(B,)`, int64 |
| `test_c4` | `compute_fisher` | Cùng key và shape với tham số model, float32, không âm, nằm trên `DEVICE`, không để lại `.grad` |
| `test_c5` | `ones_fisher`, `snapshot` | Cùng key và shape với tham số model |
| `test_c6` | `ewc_loss` | Trả tensor float32 shape `()`; danh sách rỗng thì bằng 0 |
| `test_c7` | `evaluate` | Trả list T số float trong [0,1] |
| `test_c8` (3 case: sgd, l2, ewc) | `train_sequential` | Ma trận T×T, mọi ô là float trong [0,1] |
| `test_c8_..._invalid_method` | `train_sequential` | Method sai (ví dụ `"adam"`) phải báo `ValueError` |
| `test_c9` | `save_result`, `load_results` | Tên file đúng dạng `permuted_ewc_lam100_seed3.json`; đọc lại được kết quả đã lưu |
| `test_c10` | `avg_acc`, `forgetting` | `avg_acc` trả float; `forgetting` trả list độ dài T−1 |
| `test_c11` | cả pipeline | Chạy đầu-cuối với 3 phương pháp: huấn luyện, lưu, đọc lại, vẽ biểu đồ |

| Test BEHAVIOR | Hàm | Người làm |
| --- | --- | --- |
| `test_b1` | `mask_logits` | Kiệt |
| `test_b2` | `make_model` (seed) | Kiệt |
| `test_b3` | `ones_fisher` | Hưng |
| `test_b4` | `snapshot` | Kiệt |
| `test_b5` | `compute_fisher` | Hưng |
| `test_b6` | `ewc_loss` | Kiệt |
| `test_b7` | `avg_acc`, `forgetting` | Quân |
| `test_b8` | `save_result` | Bình |

### Kết quả đúng hiện tại

Tính đến 07/10, `pytest -q` cho `27 passed, 6 failed`. 6 test fail là `test_b3`–`test_b8`, vì `fisher.py`, `ewc.py`, `metrics.py`, `eval.py` vẫn là stub. Đây là bình thường, không phải lỗi. Mỗi khi ai đó viết xong một hàm, số fail giảm. Số liệu có thể đã đổi: chạy `pytest -q` để biết trạng thái thật.

Mục tiêu: toàn bộ test pass trước Checkpoint 2 (29/10).

### Lệnh hay dùng

| Muốn | Lệnh |
| --- | --- |
| Chỉ test của mình, ví dụ Hưng | `pytest -q -k "fisher"` |
| Chỉ test hợp đồng | `pytest -q test_interface.py -k "test_c"` |
| Chỉ test hành vi | `pytest -q test_interface.py -k "test_b"` |
| Một test cụ thể | `pytest -q test_interface.py::test_b5_compute_fisher_positive` |
| Dừng ở lỗi đầu tiên | `pytest -x -q` |
| Xem tên từng test và kết quả | `pytest -v` |
| Liệt kê test, không chạy | `pytest --collect-only -q` |
| Xem chi tiết lỗi | `pytest -q --tb=long` |

### Đọc kết quả khi fail

- `AssertionError` ở `test_b*`: hàm chạy nhưng kết quả chưa đúng spec. Đọc docstring của hàm (phần "Real spec") và so với dòng `assert` bị đỏ.
- `test_c*` đỏ: bạn đã đổi chữ ký, kiểu trả về, shape hoặc dtype. Đây là lỗi nghiêm trọng vì các file khác phụ thuộc vào đúng các chữ ký đó. Sửa lại hàm, không sửa test.
- Không sửa `test_interface.py` để cho test xanh. Nếu thấy test sai, báo cả nhóm trước.

### Lỗi thường gặp

| Triệu chứng | Nguyên nhân | Cách xử lý |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'common'` | Notebook/script `import common` từ thư mục khác | `%cd` vào thư mục gốc repo, hoặc thêm repo vào `sys.path` |
| `No module named 'torch'` / `No module named 'pytest'` | Chưa cài | `pip install torch numpy matplotlib pytest` |
| `Expected all tensors to be on the same device` | Model trên GPU, batch ở CPU (hoặc ngược lại) | `.to(DEVICE)` cho batch bên trong hàm |
| `mat1 and mat2 shapes cannot be multiplied` | `x` mất chiều batch (ví dụ `(28,28)` sau `squeeze()` khi lặp từng ảnh) hoặc số pixel khác 784 | Giữ `x` dạng `(B,1,28,28)`; ảnh đơn dùng `x[i:i+1]`, không `squeeze()` |
| `KeyError` trong `ewc_loss` | Key tham số không khớp giữa model, Fisher, anchor | Dùng key của `model.named_parameters()` |
| `ValueError` từ `mask_logits` | `classes` rỗng hoặc có số ngoài 0–9 | Kiểm tra `task_classes` |
| `evaluate` lỗi khi unpack | Truyền list cặp (train, test) | Truyền `[te for _, te in tasks]` |

## Quy trình làm việc

Mỗi người làm trên branch riêng rồi tạo PR vào `main`, ví dụ `quan/data`, `hung/fisher`. Trước khi merge:

- [ ] `pytest -q` chạy xong, không có test CONTRACT hoặc `test_common.py` nào đỏ.
- [ ] Test B của hàm mình làm đã chuyển sang pass.
- [ ] Không đổi tên, chữ ký hay shape của hàm công khai mà chưa báo nhóm.
- [ ] Dán kết quả `pytest -q` (dòng cuối `N passed, M failed`) vào mô tả PR.

## Dữ liệu và kết quả

- Trên Kaggle, gốc là `/kaggle/working`; chạy máy cá nhân thì gốc là thư mục hiện tại.
- MNIST lưu ở `data/`. Kết quả lưu ở `results/{kind}_{method}_lam{lam:g}_seed{seed}.json`, gồm 7 trường: `kind`, `method`, `lam`, `seed`, `lr`, `epochs`, `acc`.
- Hai thư mục này được tạo khi chạy và nằm trong `.gitignore`, nên file kết quả không lên git. Mỗi người gửi file `results/` của mình cho Bình (Drive hoặc Dataset Kaggle) để gom và vẽ biểu đồ.