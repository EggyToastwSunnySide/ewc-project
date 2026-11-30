# EWC trên Permuted-MNIST / Split-MNIST

Tái hiện Elastic Weight Consolidation (Kirkpatrick et al., 2017, "Overcoming catastrophic forgetting in neural networks") bằng PyTorch. Đồ án môn học, nhóm 4 người.

So sánh 3 phương pháp khi học tuần tự nhiều task:

- `sgd`: không chống quên.
- `l2`: phạt khoảng cách tới tham số cũ, Fisher toàn 1.
- `ewc`: phạt có trọng số Fisher.

## Cài đặt

Python 3.10+. Nên dùng một venv riêng cài bằng pip cho repo này (`.venv/` đã có trong `.gitignore`). Trên Windows, không dùng chung env conda có MKL, vì dễ bị trùng OpenMP (xem "Lỗi thường gặp"):

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` gồm `torch torchvision numpy scipy matplotlib pytest`, không ghim phiên bản (phiên bản đã thử ghi ở đầu file). `scipy` chỉ cần cho `perturb_exp.py`.

`get_tasks` dùng `torchvision` để tải MNIST. Không file nào khác được import `torchvision`.

Chạy trên GPU NVIDIA: lệnh trên có thể cài bản torch chỉ có CPU. Card dòng RTX 50 (Blackwell) cần bản build với CUDA 12.8 trở lên; với torch 2.14 dùng bản `cu130` (driver phải hỗ trợ CUDA 13, xem `nvidia-smi`):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Dòng thứ hai phải in `True`. Khi đó `DEVICE` trong `common.py` tự thành `cuda`.

## Cấu trúc

Layout phẳng, không package. Các file import nhau kiểu `from common import ...`.

| File | Người phụ trách | Nội dung | Trạng thái |
| --- | --- | --- | --- |
| `common.py` | Kiệt | `DEVICE`, đường dẫn, kiểu dữ liệu, `make_model`, `mask_logits` | Xong |
| `data.py` | Quân | `get_tasks` (MNIST, split / permuted) | Xong |
| `metrics.py` | Quân | `avg_acc`, `forgetting` | Xong |
| `fisher.py` | Hưng | `compute_fisher`, `ones_fisher` | Xong |
| `ewc.py` | Kiệt | `snapshot`, `ewc_loss`, `train_sequential` | Xong |
| `eval.py` | Bình | `evaluate`, `save_result`, `load_results`, `plot_final_accuracy` | Xong |
| `fakes.py` | Kiệt | `fake_tasks`: dữ liệu giả cho test | Xong |
| `test_common.py` | Kiệt | Test riêng cho `common.py` | Xong |
| `test_fisher.py` | Hưng | Test riêng cho `fisher.py` | Xong |
| `test_ewc.py` | Kiệt | Test riêng cho `ewc.py` | Xong |
| `test_eval.py` | Bình | Test riêng cho `eval.py` | Xong |
| `test_data.py` | Quân | Test riêng cho phần tách validation (`holdout="val"`) của `data.py` | Xong |
| `test_interface.py` | | Test cho toàn bộ interface | Xong |

Từ 30/10, mọi hàm đã được cài đặt theo spec ghi trong docstring của nó (phần "Spec").

## Quy ước chung

- `x`: float32 `(B,1,28,28)`, giá trị trong [0,1]. `y`: int64 `(B,)`, nhãn gốc 0–9. `logits`: `(B,10)`.
- `Params = dict[str, Tensor]`, key theo `model.named_parameters()`: `"1.weight"(400,784)`, `"1.bias"(400,)`, `"3.weight"(400,400)`, `"3.bias"(400,)`, `"5.weight"(10,400)`, `"5.bias"(10,)`.
- `AccMatrix`: ma trận T×T, giá trị 0–1. `acc[t][j]` = accuracy task j sau khi học xong task t. Ô j>t cũng được đo.
- Batch nằm trên CPU. Model, Fisher và anchor nằm trên `DEVICE`.
- Không thêm, đổi tên hay xóa hàm công khai khi chưa báo cả nhóm. Các file khác phụ thuộc vào đúng các chữ ký này.

## Chạy kiểm thử

Gần như mọi test dùng dữ liệu giả từ `fake_tasks`, không cần mạng hay GPU. Riêng `test_c3` gọi `get_tasks` thật: cần `torchvision`, và lần chạy đầu tải MNIST vào `data/` nên cần mạng (trên Kaggle phải bật Internet cho notebook).

Mở terminal **tại thư mục gốc của repo** (nơi có `common.py`), rồi:

```bash
pytest -q
```

Từ thư mục khác thì truyền đường dẫn: `pytest -q <đường dẫn repo>`. Notebook hoặc script ở thư mục khác phải `%cd` vào repo, hoặc chèn repo vào **đầu** `sys.path` trước khi `import common`: `import sys; sys.path.insert(0, r"<đường dẫn repo>")`. Không dùng `sys.path.append`: nếu môi trường có cài package trùng tên (ví dụ `common`, `data`, `metrics`, `fisher` trên PyPI) thì Python sẽ import nhầm package đó. Trên Kaggle, copy code sang `/kaggle/working` (thư mục ghi được) rồi chạy `python -m pytest -q` ở đó.

### Các loại test

- `test_common.py`: test riêng cho `make_model` và `mask_logits`.
- `test_fisher.py`, `test_ewc.py`, `test_eval.py`, `test_data.py`: test riêng cho từng module, do người phụ trách module đó viết.
- Test CONTRACT (`test_c1`–`test_c11` trong `test_interface.py`): chỉ kiểm "hình dạng" của mọi hàm (kiểu, shape, dtype), không kiểm giá trị đúng sai. Ai đổi chữ ký hay shape thì test C của hàm đó đỏ.
- Test BEHAVIOR (`test_b1`–`test_b8`): kiểm giá trị thật.

Tất cả các loại trên đều phải pass.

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

Mọi module đã cài xong, nên `pytest -q` phải xanh hoàn toàn (`0 failed`). Test đỏ là lỗi thật: báo người phụ trách file đó.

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

- `AssertionError` ở `test_b*`: hàm chạy nhưng kết quả chưa đúng spec. Đọc docstring của hàm (phần "Spec") và so với dòng `assert` bị đỏ.
- `test_c*` đỏ: bạn đã đổi chữ ký, kiểu trả về, shape hoặc dtype. Đây là lỗi nghiêm trọng vì các file khác phụ thuộc vào đúng các chữ ký đó. Sửa lại hàm, không sửa test.
- Không sửa `test_interface.py` để cho test xanh. Nếu thấy test sai, báo cả nhóm trước.

### Lỗi thường gặp

| Triệu chứng | Nguyên nhân | Cách xử lý |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'common'` | Notebook/script `import common` từ thư mục khác | `%cd` vào thư mục gốc repo, hoặc `sys.path.insert(0, r"<đường dẫn repo>")` |
| `AttributeError: module 'common' has no attribute 'make_model'` (hoặc tương tự với `data`, `metrics`, `fisher`) | Import nhầm package trùng tên đã cài trong môi trường, thường do dùng `sys.path.append` | Dùng `sys.path.insert(0, ...)`; kiểm tra bằng `import common; print(common.__file__)` |
| `Fatal Python error: Aborted` khi chạy `test_eval.py` (matplotlib) trên Windows + conda | Trùng thư viện OpenMP giữa torch và MKL của conda | Dùng venv riêng cài bằng pip (xem "Cài đặt") |
| `No module named 'torch'` / `'torchvision'` / `'pytest'` / `'scipy'` | Chưa cài | `pip install -r requirements.txt` |
| `Expected all tensors to be on the same device` | Model trên GPU, batch ở CPU (hoặc ngược lại) | `.to(DEVICE)` cho batch bên trong hàm |
| `mat1 and mat2 shapes cannot be multiplied` | `x` mất chiều batch (ví dụ `(28,28)` sau `squeeze()` khi lặp từng ảnh) hoặc số pixel khác 784 | Giữ `x` dạng `(B,1,28,28)`; ảnh đơn dùng `x[i:i+1]`, không `squeeze()` |
| `KeyError` trong `ewc_loss` | Key tham số không khớp giữa model, Fisher, anchor | Dùng key của `model.named_parameters()` |
| `ValueError` từ `mask_logits` | `classes` rỗng hoặc có số ngoài 0–9 | Kiểm tra `task_classes` |
| `evaluate` lỗi khi unpack | Truyền list cặp (train, test) | Truyền `[te for _, te in tasks]` |
| `FloatingPointError: non-finite loss ... training diverged` từ `train_sequential` | SGD phân kỳ vì `lr·λ` quá lớn (xem "Chọn λ" bên dưới) | Giảm `lam` hoặc `lr`. Script sweep nên bắt lỗi này và ghi run đó là "diverged" |
| `ValueError: method 'l2' has several lambdas ...` từ `plot_final_accuracy` | Kết quả có nhiều λ cho cùng một method mà chưa chọn | Truyền `lam={"l2": ..., "ewc": ...}`, với λ chọn trên validation |
| `ValueError: tasks and task_classes length mismatch` từ `train_sequential` | Số phần tử của `tasks` và `task_classes` khác nhau | Dùng đúng cặp `tasks, task_classes` trả về từ cùng một lần gọi `get_tasks` |
| `ValueError: zip() argument 2 is shorter/longer ...` từ `ewc_loss` | `fishers` và `anchors` lệch độ dài | Mỗi task cũ phải có đúng một Fisher và một anchor, thêm vào cùng lúc |

## Quy trình làm việc

Mỗi người làm trên branch riêng rồi tạo PR vào `main`, ví dụ `quan/data`, `hung/fisher`. Trước khi tạo branch mới hoặc sửa tiếp, lấy `main` mới nhất để tránh conflict (trên Windows PowerShell 5.1 chạy từng lệnh một, không nối bằng `&&`):

```bash
git switch main
git pull
```

Trước khi merge:

- [ ] `pytest -q` xanh hoàn toàn (`0 failed`).
- [ ] Không đổi tên, chữ ký hay shape của hàm công khai mà chưa báo nhóm.
- [ ] Dán kết quả `pytest -q` (dòng cuối `N passed, M failed`) vào mô tả PR.

## Dữ liệu và kết quả

- Trên Kaggle, gốc là `/kaggle/working`; chạy máy cá nhân thì gốc là thư mục hiện tại.
- MNIST lưu ở `data/`. Kết quả lưu ở `results/{kind}_{method}_lam{lam:g}_seed{seed}.json`, gồm 7 trường bắt buộc: `kind`, `method`, `lam`, `seed`, `lr`, `epochs`, `acc`, cộng mọi khóa thêm có trong `params` của `save_result` (ví dụ `runtime_s`).
- Hai thư mục này được tạo khi chạy và nằm trong `.gitignore`, nên file kết quả không lên git. Mỗi người gửi file `results/` của mình cho Bình (Drive hoặc Dataset Kaggle) để gom và vẽ biểu đồ.

## Chọn λ

- Chọn λ trên dữ liệu validation tách ra từ tập train, không chọn theo test accuracy (sẽ làm rò rỉ tập test).
- Validation lấy bằng `get_tasks(kind, n_tasks, seed=seed, holdout="val", val_frac=0.1)`: mỗi task giữ lại 10% ảnh train làm validation, loader thứ hai là validation và tập test không được dùng. Cách tách cố định theo `seed`, giống nhau cho mọi method. Mặc định `holdout="test"` cho kết quả như cũ.
- Tên file của `save_result` không có `holdout`, nên kết quả validation phải lưu riêng: `save_result(..., params={"lr": lr, "epochs": epochs, "holdout": "val"}, out_dir="results/val")`. Kết quả cuối trên test lưu ở `results/` như bình thường.
- Quy trình: sweep λ với `holdout="val"` (1 seed), chọn λ có avg acc validation cao nhất cho mỗi method, rồi chạy bản cuối với `holdout="test"` (train trên toàn bộ tập train) và 3 seed.
- Khi kết quả có nhiều λ cho cùng một method, `plot_final_accuracy(results, kind, out_path, lam={"l2": ..., "ewc": ...})` bắt buộc phải có `lam`.
- Phần phạt cộng dồn qua mọi task trước, nên SGD ổn định khi xấp xỉ `lr·λ·k < 2` với `l2` (k = số task đã học trước task hiện tại) và `lr·λ·max(ΣF) < 2` với `ewc`. Ví dụ Permuted-MNIST 10 task (k tối đa là 9): với `lr=0.1`, λ của `l2` cần nhỏ hơn khoảng 2.2; với `lr=1e-3` thì khoảng 220. Vượt ngưỡng thì `train_sequential` báo `FloatingPointError`.

## Thí nghiệm chính

- Làm trên Permuted-MNIST 10 task, nhiều epoch mỗi task, nhiều seed.
- Cấu hình chung cho cả 3 phương pháp (chốt ở issue #6): SGD `lr=0.1`, `epochs=10` mỗi task, batch 128. Với cấu hình này task 0 đạt khoảng 0.97 (số đo ở issue #5), mỗi run khoảng 15 phút trên GPU.
- Phân công: SGD (Quân), L2 (Hưng), EWC (Kiệt). Gửi `results/` và `results/val/` cho Bình để gom và vẽ biểu đồ.
- Lý do: lần chạy thử pipeline (30/10, 1 seed) với 3 task và 1 epoch cho thấy SGD gần như không quên, nên chưa thấy khác biệt giữa các phương pháp. Split-MNIST có mask theo task cũng gần như không quên với mọi phương pháp.
- Kết quả của lần chạy thử đó chỉ để kiểm tra pipeline, không đưa vào báo cáo.

## Tái tạo kết quả báo cáo

Chạy tại thư mục gốc repo, sau khi `pytest -q` xanh. Mỗi run (1 method, 1 λ, 1 seed) mất khoảng 15 phút trên GPU. Kết quả validation ghi vào `results/val/`, kết quả test ghi vào `results/`.

Bảng kết quả cuối trên test (SGD, L2, EWC; 3 seed 0, 1, 2) và bảng sweep λ của EWC trên validation:

```bash
python run_experiment.py sgd
python run_experiment.py ewc --lams 0.3 1 3 10 30 50 70 100
python l2_run_exp.py --holdout val  --epochs 10 --lr 0.1 --lams 1e-6 1e-5 1e-4 1e-3 0.01 0.1 1 --seeds 0
python l2_run_exp.py --holdout test --epochs 10 --lr 0.1 --lams 1e-05
```

- `run_experiment.py sgd`: chỉ chạy bản cuối trên test, 3 seed, λ = 0.
- `run_experiment.py ewc --lams ...`: sweep trên validation (seed 0, λ tăng dần, dừng ở λ đầu tiên phân kỳ, ở đây là 100), rồi tự chọn λ có avg acc validation cao nhất (30) và chạy 3 seed trên test. Muốn chỉ định λ: `--stage final --lam 30`. Không có `--lams` thì script dùng danh sách mặc định khác với báo cáo.
- L2: dùng `l2_run_exp.py`, chạy hai lệnh riêng cho validation và test. λ = 1e-5 là giá trị tốt nhất trên validation.
- Chạy thử nhanh, không ghi gì vào repo: `python run_experiment.py ewc --dry-run` (khoảng 1 phút).
- Run đã có file JSON thì được bỏ qua, nên có thể dừng bằng Ctrl+C rồi chạy lại cùng lệnh.

Thí nghiệm nhiễu trọng số: lệnh chạy và bảng kết quả ở `PERTURB_RESULTS.md` (`perturb_exp.py`, `analyze_test.py`). Thí nghiệm gộp penalty và xáo Fisher: `run_ewc_merge.py` (`python run_ewc_merge.py --check` kiểm tra công thức không cần MNIST; xem `python run_ewc_merge.py --help`), hình vẽ bằng `plot_ewc_experiments.py`.