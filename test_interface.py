"""Interface tests. Uses fake_tasks, except test_c3, which loads real MNIST via data.get_tasks
(needs torchvision; downloads MNIST into DATA_DIR on the first run).

CONTRACT tests (test_cN_*) check types, shapes and dtypes of every public function.
BEHAVIOR tests (test_bN_*) check actual values. All of them must pass.
"""
import json
import os
import re

import pytest
import torch

from common import DEVICE, make_model, mask_logits
from data import get_tasks
from eval import evaluate, load_results, plot_final_accuracy, save_result
from ewc import ewc_loss, snapshot, train_sequential
from fakes import fake_tasks
from fisher import compute_fisher, ones_fisher
from metrics import avg_acc, forgetting

EXPECTED_SHAPES = {
    "1.weight": (400, 784), "1.bias": (400,),
    "3.weight": (400, 400), "3.bias": (400,),
    "5.weight": (10, 400), "5.bias": (10,),
}
METHODS = ["sgd", "l2", "ewc"]


def check_params_like_model(params, model):
    named = dict(model.named_parameters())
    assert set(params) == set(named)
    for n, p in named.items():
        assert params[n].shape == p.shape


# ---------------------------------------------------------------- CONTRACT tests

def test_c1_make_model_shapes():
    m = make_model()
    out = m(torch.zeros(4, 1, 28, 28, device=DEVICE))
    assert out.shape == (4, 10)
    assert {n: tuple(p.shape) for n, p in m.named_parameters()} == EXPECTED_SHAPES


def test_c2_mask_logits_shape_dtype():
    logits = torch.randn(4, 10)
    out = mask_logits(logits, [2, 3])
    assert out.shape == logits.shape
    assert out.dtype.is_floating_point


@pytest.mark.parametrize("kind,n_tasks,expected_classes", [
    ("split", 3, [[0, 1], [2, 3], [4, 5]]),
    ("permuted", 3, [list(range(10))] * 3),
])
def test_c3_get_tasks_format(kind, n_tasks, expected_classes):
    tasks, task_classes = get_tasks(kind, n_tasks, batch_size=16)
    assert len(tasks) == n_tasks
    assert task_classes == expected_classes
    for train, test in tasks:
        for loader in (train, test):
            x, y = next(iter(loader))
            assert x.shape[1:] == (1, 28, 28)
            assert x.dtype == torch.float32
            assert x.min() >= 0 and x.max() <= 1
            assert y.shape == (x.shape[0],)
            assert y.dtype == torch.int64


def test_c4_compute_fisher_format():
    tasks, classes = fake_tasks("permuted", 1)
    m = make_model()
    f = compute_fisher(m, tasks[0][0], classes[0], n_samples=20)
    check_params_like_model(f, m)
    for v in f.values():
        assert v.dtype == torch.float32
        assert (v >= 0).all()
        assert v.device.type == torch.device(DEVICE).type
    assert all(p.grad is None for p in m.parameters())


def test_c5_ones_fisher_and_snapshot_format():
    m = make_model()
    check_params_like_model(ones_fisher(m), m)
    check_params_like_model(snapshot(m), m)


def test_c6_ewc_loss_format():
    m = make_model()
    loss = ewc_loss(m, [], [], 1.0)
    assert isinstance(loss, torch.Tensor)
    assert loss.dtype == torch.float32
    assert loss.shape == ()
    assert loss.item() == 0.0
    loss = ewc_loss(m, [ones_fisher(m)], [snapshot(m)], 1.0)
    assert loss.dtype == torch.float32 and loss.shape == ()


def test_c7_evaluate_format():
    tasks, classes = fake_tasks("split", 3)
    accs = evaluate(make_model(), [te for _, te in tasks], classes)
    assert len(accs) == 3
    assert all(isinstance(a, float) and 0 <= a <= 1 for a in accs)


@pytest.mark.parametrize("method", METHODS)
def test_c8_train_sequential_format(method):
    tasks, classes = fake_tasks("permuted", 2)
    acc = train_sequential(make_model(), tasks, classes, method, lam=1.0, epochs=1)
    assert len(acc) == 2
    for row in acc:
        assert len(row) == 2
        assert all(isinstance(a, float) and 0 <= a <= 1 for a in row)


def test_c8_train_sequential_invalid_method():
    tasks, classes = fake_tasks("permuted", 2)
    with pytest.raises(ValueError):
        train_sequential(make_model(), tasks, classes, "adam", lam=1.0, epochs=1)


def test_c9_save_and_load(tmp_path):
    acc = [[0.9, 0.2], [0.7, 0.95]]
    path = save_result("permuted", "ewc", 100.0, 3, acc, {"lr": 1e-3, "epochs": 1}, out_dir=str(tmp_path))
    assert os.path.basename(path) == "permuted_ewc_lam100_seed3.json"
    assert re.search(r"permuted_ewc_lam100_seed3\.json$", path)
    assert any(r["acc"] == acc for r in load_results(str(tmp_path)))


def test_c10_metrics_format():
    acc = [[0.5, 0.1, 0.1], [0.4, 0.6, 0.1], [0.3, 0.5, 0.7]]
    assert isinstance(avg_acc(acc), float)
    f = forgetting(acc)
    assert isinstance(f, list) and len(f) == 2


def test_c11_end_to_end_smoke(tmp_path):
    tasks, classes = fake_tasks("split", 2)
    out_dir = str(tmp_path / "results")
    for method in METHODS:
        acc = train_sequential(make_model(0), tasks, classes, method, lam=10.0, epochs=1)
        save_result("split", method, 10.0, 0, acc, {"lr": 1e-3, "epochs": 1}, out_dir=out_dir)
    results = load_results(out_dir)
    assert len(results) >= 3
    out_path = str(tmp_path / "plots" / "split.png")
    plot_final_accuracy(results, "split", out_path)
    assert os.path.exists(out_path)


# ---------------------------------------------------------------- BEHAVIOR tests

def test_b1_mask_logits_masks():
    x = torch.zeros(1, 10)
    out = mask_logits(x, [2, 3])
    finite = torch.isfinite(out[0])
    assert finite.sum().item() == 2
    assert finite[2] and finite[3]
    assert torch.equal(x, torch.zeros(1, 10))


def test_b2_make_model_seeded():
    a, b, c = make_model(0), make_model(0), make_model(1)
    pa, pb, pc = dict(a.named_parameters()), dict(b.named_parameters()), dict(c.named_parameters())
    assert all(torch.equal(pa[n], pb[n]) for n in pa)
    assert not all(torch.equal(pa[n], pc[n]) for n in pa)


def test_b3_ones_fisher_is_ones():
    f = ones_fisher(make_model())
    assert all((v == 1).all() for v in f.values())


def test_b4_snapshot_copies():
    m = make_model()
    snap = snapshot(m)
    for n, p in m.named_parameters():
        assert torch.equal(snap[n], p.detach())
    before = {n: v.clone() for n, v in snap.items()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    assert all(torch.equal(snap[n], before[n]) for n in snap)


def test_b5_compute_fisher_positive():
    tasks, classes = fake_tasks("permuted", 1)
    f = compute_fisher(make_model(), tasks[0][0], classes[0], n_samples=20)
    assert any((v > 0).any() for v in f.values())


def test_b6_ewc_loss_values():
    m = make_model()
    fishers, anchors = [ones_fisher(m)], [snapshot(m)]
    assert ewc_loss(m, fishers, anchors, 1.0).item() == 0.0
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    loss = ewc_loss(m, fishers, anchors, 1.0)
    assert loss.item() > 0
    loss.backward()
    assert any(p.grad is not None for p in m.parameters())


def test_b7_metrics_values():
    acc = [[.98, .4, .35], [.9, .97, .38], [.8, .88, .97]]
    assert avg_acc(acc) == pytest.approx(0.883, abs=1e-2)
    assert forgetting(acc) == pytest.approx([0.18, 0.09], abs=1e-2)


def test_b8_save_result_writes_json(tmp_path):
    acc = [[0.9, 0.2], [0.7, 0.95]]
    path = save_result("split", "l2", 1.0, 0, acc, {"lr": 1e-3, "epochs": 2}, out_dir=str(tmp_path))
    assert os.path.isfile(path)
    with open(path) as fh:
        data = json.load(fh)
    assert set(data) == {"kind", "method", "lam", "seed", "lr", "epochs", "acc"}
    assert data["acc"] == acc
