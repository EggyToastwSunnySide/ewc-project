"""Tests for perturb_exp.py (v2). Run: pytest test_perturb_exp.py -q
Synthetic data only, no MNIST needed. Runs on both CPU and GPU."""
import pytest
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

import perturb_exp as pe
from common import DEVICE
from eval import evaluate
from fakes import fake_tasks
from fisher import compute_fisher

NORMS = [0.1, 1.0, 5.0, 50.0]


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 8), nn.ReLU(), nn.Linear(8, 10)).to(DEVICE)
    with torch.no_grad():                       # kill hidden unit 0 so some Fisher entries are exactly 0
        model[1].weight[0].zero_()
        model[1].bias[0] = -1.0
    tasks, classes = fake_tasks("permuted", n_tasks=1, seed=0)
    F = compute_fisher(model, tasks[0][0], classes[0], n_samples=64)
    flat_F = torch.cat([F[n].flatten() for n, _ in model.named_parameters()]).cpu()
    theta0 = parameters_to_vector(model.parameters()).detach().clone()
    assert 0 < int((flat_F == 0).sum()) < flat_F.numel()     # both subsets non-empty
    return model, tasks[0][1], classes[0], flat_F, theta0


def run_spy(model, theta0, scale, norm, loader, cls, seed=5):
    """Call acc_under_noise; return (acc, theta - theta0 at evaluation time)."""
    seen, real = [], pe.evaluate
    pe.evaluate = lambda m, l, c: (seen.append(parameters_to_vector(m.parameters()).detach().cpu() - theta0.cpu()),
                                   real(m, l, c))[1]
    try:
        acc = pe.acc_under_noise(model, theta0, scale, norm, seed, loader, cls)
    finally:
        pe.evaluate = real
    return acc, seen[0]


def test_equal_norm_all_modes(setup):
    model, loader, cls, flat_F, theta0 = setup
    for norm in NORMS:
        got = [run_spy(model, theta0, pe.make_scale(flat_F, m), norm, loader, cls)[1].norm().item()
               for m in pe.ALL_MODES]
        assert got == pytest.approx([norm] * len(pe.ALL_MODES), rel=1e-4), (norm, got)


def test_noise_only_on_intended_subset(setup):
    model, loader, cls, flat_F, theta0 = setup
    zero, pos = flat_F == 0, flat_F > 0
    for mode, off, on in [("uniform_pos", zero, pos), ("inv_fisher_pos", zero, pos), ("zero_only", pos, zero)]:
        d = run_spy(model, theta0, pe.make_scale(flat_F, mode), 5.0, loader, cls)[1]
        assert torch.all(d[off] == 0), mode                  # exactly 0 outside the subset
        assert d[on].norm().item() == pytest.approx(5.0, rel=1e-4), mode


def test_inv_fisher_pos_ranks_among_positive_only(setup):
    flat_F = setup[3]
    s = pe.make_scale(flat_F, "inv_fisher_pos")
    pos = flat_F > 0
    n = int(pos.sum())
    assert s[pos][flat_F[pos].argmax()] == pytest.approx(1.0 / n)   # most important positive weight: smallest scale
    assert s[pos].max() == pytest.approx(1.0)                      # least important positive weight: scale 1


def test_ties_get_one_scale():
    """All zero-Fisher weights share one scale, the largest in inv_fisher."""
    F = torch.tensor([0.0, 0.0, 0.0, 1e-30, 1e-3, 1.0])
    inv = pe.make_scale(F, "inv_fisher")
    assert inv[0] == inv[1] == inv[2] and inv[0] == inv.max()
    assert inv[3] < inv[0]                    # 1e-30 vs 0 already ranks apart
    const = pe.make_scale(torch.zeros(5), "inv_fisher")
    assert torch.allclose(const, const[0].expand(5))   # all ties -> same as uniform after renormalising


def test_norm0_equals_baseline_and_theta0_unchanged(setup):
    model, loader, cls, flat_F, theta0 = setup
    keep = theta0.clone()
    base = evaluate(model, [loader], [cls])[0]
    for mode in pe.ALL_MODES:
        scale = pe.make_scale(flat_F, mode)
        assert pe.acc_under_noise(model, theta0, scale, 0.0, 3, loader, cls) == base, mode
        pe.acc_under_noise(model, theta0, scale, 50.0, 3, loader, cls)
        assert torch.equal(theta0, keep)
        assert torch.equal(parameters_to_vector(model.parameters()), keep)
    lo, hi = theta0.data_ptr(), theta0.data_ptr() + theta0.numel() * theta0.element_size()
    assert not any(lo <= p.data_ptr() < hi for p in model.parameters())   # parameters do not alias theta0


def test_restore_on_exception(setup):
    model, loader, cls, flat_F, theta0 = setup
    real = pe.evaluate
    pe.evaluate = lambda *a: 1 / 0
    try:
        with pytest.raises(ZeroDivisionError):
            pe.acc_under_noise(model, theta0, pe.make_scale(flat_F, "uniform"), 5.0, 1, loader, cls)
    finally:
        pe.evaluate = real
    assert torch.equal(parameters_to_vector(model.parameters()), theta0)


def test_paired_stats_ddof1():
    runs = {("a", 1.0, 0, 0): [0.9, 0.7], ("b", 1.0, 0, 0): [0.5, 0.5],    # diff 0.3
            ("a", 1.0, 0, 1): [0.6, 0.6], ("b", 1.0, 0, 1): [0.5, 0.5]}    # diff 0.1
    mu, sd, n = pe.paired_stats(runs, ["a", "b"], [1.0], pairs=[("a", "b")])["a-b"][1.0]
    assert (mu, n) == (pytest.approx(0.2), 2) and sd == pytest.approx(0.1414213, rel=1e-5)
