"""Extra tests for eval.py (owner: Bình). Run: pytest -q test_eval.py"""
import json
import os

import numpy as np
import pytest
import torch
from torch import nn

from common import make_model
from eval import evaluate, load_results, plot_final_accuracy, save_result
from fakes import fake_tasks


def test_evaluate_chance_level_and_state():
    tasks, classes = fake_tasks("split", 3)
    m = make_model(0)
    m.train()
    accs = evaluate(m, [te for _, te in tasks], classes)
    assert len(accs) == 3 and all(0 <= a <= 1 for a in accs)
    assert all(abs(a - 0.5) < 0.2 for a in accs)          # 2 classes -> about 0.5
    assert m.training                                      # mode restored
    assert all(p.grad is None for p in m.parameters())
    m.eval()
    evaluate(m, [te for _, te in tasks], classes)
    assert not m.training


def test_evaluate_known_accuracy():
    # a "model" that always predicts digit 3 -> accuracy = share of label 3 in a split task {2,3}
    class Const(nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], 10, device=x.device); out[:, 3] = 5.0
            return out
    tasks, classes = fake_tasks("split", 2)
    got = evaluate(Const(), [te for _, te in tasks], classes)
    ys = torch.cat([y for _, y in tasks[1][1]])
    assert got[1] == pytest.approx((ys == 3).float().mean().item())
    y0 = torch.cat([y for _, y in tasks[0][1]])
    assert got[0] == pytest.approx((y0 == 0).float().mean().item())   # digit 3 masked; ties -> first allowed class (0)


def test_evaluate_length_mismatch_raises():
    tasks, classes = fake_tasks("split", 3)
    with pytest.raises(ValueError):
        evaluate(make_model(0), [te for _, te in tasks][:2], classes)


def test_save_result_extra_key_and_required_params(tmp_path):
    acc = [[0.9, 0.2], [0.7, 0.95]]
    p = save_result("split", "ewc", 10.0, 0, acc, {"lr": 1e-3, "epochs": 1, "runtime_s": 12.5}, out_dir=str(tmp_path))
    assert load_results(str(tmp_path))[0]["runtime_s"] == 12.5
    with pytest.raises(ValueError):
        save_result("split", "ewc", 10.0, 1, acc, {"epochs": 1}, out_dir=str(tmp_path))      # lr missing
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]


def test_save_load_roundtrip_and_validation(tmp_path):
    acc = [[0.9, 0.2], [0.7, 0.95]]
    p = save_result("split", "ewc", 1000.0, 2, acc, {"lr": 1e-3, "epochs": 2}, out_dir=str(tmp_path))
    assert os.path.basename(p) == "split_ewc_lam1000_seed2.json"
    assert load_results(str(tmp_path))[0]["acc"] == acc
    assert load_results(str(tmp_path / "missing")) == []
    with pytest.raises(ValueError):
        save_result("split", "sgd", 0.0, 0, [[1.5]], {"lr": 1e-3, "epochs": 1}, out_dir=str(tmp_path))


def test_plot_multi_seed_and_multi_lambda(tmp_path):
    out = str(tmp_path / "p" / "f.png")
    for m, lam in [("sgd", 0.0), ("l2", 10.0), ("l2", 100.0), ("ewc", 1000.0)]:
        for s in range(3):
            a = np.clip(np.tril(np.full((3, 3), 0.9 - 0.05 * s)) + np.triu(np.full((3, 3), 0.5), 1), 0, 1)
            save_result("split", m, lam, s, a.tolist(), {"lr": 1e-3, "epochs": 1}, out_dir=str(tmp_path))
    with pytest.raises(ValueError):                         # l2 has two lambdas, none chosen
        plot_final_accuracy(load_results(str(tmp_path)), "split", out)
    with pytest.raises(ValueError):                         # chosen lambda not present
        plot_final_accuracy(load_results(str(tmp_path)), "split", out, lam={"l2": 5.0})
    plot_final_accuracy(load_results(str(tmp_path)), "split", out, lam={"l2": 100.0})
    assert os.path.getsize(out) > 1000 and os.path.exists(str(tmp_path / "p" / "f.csv"))
    assert "±" in open(str(tmp_path / "p" / "f.csv"), encoding="utf-8-sig").read()
    with pytest.raises(ValueError):
        plot_final_accuracy(load_results(str(tmp_path)), "permuted", out)
