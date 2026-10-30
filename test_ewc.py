"""Tests for ewc.py (snapshot, ewc_loss, train_sequential), written from the spec.

Data: fakes.fake_tasks only (no MNIST, no network). To test ewc.py on its own, independent of fisher.py and
eval.py, the train_sequential tests replace ewc.ones_fisher / ewc.compute_fisher (all-ones Fisher) and
ewc.evaluate (real accuracy) with recording fakes. The end-to-end run with the real functions is covered by
test_c8 in test_interface.py.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import ewc
from common import DEVICE, make_model, mask_logits
from fakes import fake_tasks

METHODS = ["sgd", "l2", "ewc"]


# ---------------------------------------------------------------- helpers

def on_device(t):
    return t.device.type == torch.device(DEVICE).type


def params_of(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def ones_like_params(model):
    return {n: torch.ones_like(p).detach() for n, p in model.named_parameters()}


def accuracy(model, loaders, task_classes):
    """Real per-task accuracy: eval mode + no_grad, masked argmax, previous train/eval mode restored."""
    was_training = model.training
    model.eval()
    accs = []
    try:
        with torch.no_grad():
            for loader, cls in zip(loaders, task_classes):
                correct = total = 0
                for x, y in loader:
                    pred = mask_logits(model(x.to(DEVICE)), cls).argmax(1).cpu()
                    correct += (pred == y).sum().item()
                    total += y.numel()
                accs.append(correct / total)
    finally:
        model.train(was_training)
    return accs


def tiny():
    """nn.Linear(2, 1) with theta = (weight [[1, 2]], bias [0.5]) and two hand-made (Fisher, anchor) tasks."""
    m = nn.Linear(2, 1).to(DEVICE)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.0, 2.0]]))
        m.bias.copy_(torch.tensor([0.5]))

    def params(w, b):
        return {"weight": torch.tensor([w], device=DEVICE), "bias": torch.tensor([b], device=DEVICE)}

    task1 = params([2.0, 3.0], 4.0), params([0.0, 1.0], 1.0)  # penalty = lam/2 * (2*1 + 3*1 + 4*0.25) = 3 * lam
    task2 = params([1.0, 0.5], 2.0), params([2.0, 2.0], 0.0)  # penalty = lam/2 * (1*1 + 0.5*0 + 2*0.25) = 0.75 * lam
    return m, task1, task2


@pytest.fixture
def spies(monkeypatch):
    """Recording fakes for ewc.ones_fisher / ewc.compute_fisher / ewc.evaluate.

    Every record stores k = number of evaluate calls made so far (= index of the task just trained).
    evals[k].params = copy of the model parameters at the end of task k.
    """
    rec = SimpleNamespace(ones=[], fisher=[], evals=[])

    def fake_ones_fisher(model):
        rec.ones.append(SimpleNamespace(k=len(rec.evals), model=model))
        return ones_like_params(model)

    def fake_compute_fisher(model, loader, classes, *args, **kwargs):
        rec.fisher.append(SimpleNamespace(k=len(rec.evals), model=model, loader=loader, classes=list(classes)))
        return ones_like_params(model)

    def fake_evaluate(model, test_loaders, task_classes):
        out = accuracy(model, test_loaders, task_classes)
        rec.evals.append(SimpleNamespace(model=model, loaders=list(test_loaders),
                                         classes=[list(c) for c in task_classes], out=out,
                                         params=params_of(model)))
        return list(out)

    monkeypatch.setattr(ewc, "ones_fisher", fake_ones_fisher)
    monkeypatch.setattr(ewc, "compute_fisher", fake_compute_fisher)
    monkeypatch.setattr(ewc, "evaluate", fake_evaluate)
    return rec


@pytest.fixture
def sgd_spy(monkeypatch, spies):
    """Records every torch.optim.SGD built; opt.step_tasks = task index (spies k) at each step."""
    created = []

    class SpySGD(torch.optim.SGD):
        def __init__(self, params, *args, **kwargs):
            super().__init__(params, *args, **kwargs)
            self.step_tasks = []
            self.register_step_post_hook(lambda opt, a, kw: opt.step_tasks.append(len(spies.evals)))
            created.append(self)

    monkeypatch.setattr(torch.optim, "SGD", SpySGD)
    return created


# ---------------------------------------------------------------- snapshot

def test_snapshot_keys_shapes_dtype_device():
    m = make_model()
    snap = ewc.snapshot(m)
    named = dict(m.named_parameters())
    assert set(snap) == set(named)
    for n, p in named.items():
        assert snap[n].shape == p.shape
        assert snap[n].dtype == p.dtype
        assert on_device(snap[n])


def test_snapshot_values_equal_params():
    m = make_model(3)
    snap = ewc.snapshot(m)
    assert all(torch.equal(snap[n], p.detach()) for n, p in m.named_parameters())


def test_snapshot_is_detached():
    snap = ewc.snapshot(make_model())
    assert all(not v.requires_grad and v.grad_fn is None for v in snap.values())


def test_snapshot_is_independent_copy():
    m = make_model()
    expected = params_of(m)
    snap = ewc.snapshot(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    assert all(torch.equal(snap[n], expected[n]) for n in expected)
    for v in snap.values():  # and writing to the snapshot does not touch the model
        v.zero_()
    assert all(torch.equal(p.detach(), expected[n] + 1.0) for n, p in m.named_parameters())


# ---------------------------------------------------------------- ewc_loss

def test_ewc_loss_empty_lists_is_exact_zero():
    loss = ewc.ewc_loss(make_model(), [], [], 123.0)
    assert isinstance(loss, torch.Tensor)
    assert loss.dtype == torch.float32
    assert loss.shape == ()
    assert on_device(loss)
    assert loss.item() == 0.0


def test_ewc_loss_zero_at_anchor():
    m = make_model()
    g = torch.Generator().manual_seed(0)
    rand_fisher = {n: torch.rand(p.shape, generator=g).to(DEVICE) for n, p in m.named_parameters()}
    loss = ewc.ewc_loss(m, [rand_fisher, ones_like_params(m)], [params_of(m), params_of(m)], 7.0)
    assert loss.item() == 0.0


def test_ewc_loss_hand_computed_tiny_model():
    m, (f1, a1), _ = tiny()
    loss = ewc.ewc_loss(m, [f1], [a1], 3.0)
    assert loss.dtype == torch.float32
    assert loss.shape == ()
    assert on_device(loss)
    assert loss.item() == pytest.approx(9.0)


def test_ewc_loss_linear_in_lam():
    m = make_model()
    anchors = [params_of(m)]
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01 * torch.randn(p.shape, generator=g).to(DEVICE))
    fishers = [ones_like_params(m)]
    l0, l1, l25 = (ewc.ewc_loss(m, fishers, anchors, lam).item() for lam in (0.0, 1.0, 2.5))
    assert l0 == 0.0
    assert l1 > 0
    assert l25 == pytest.approx(2.5 * l1, rel=1e-5)


def test_ewc_loss_sums_over_tasks():
    m, (f1, a1), (f2, a2) = tiny()
    both = ewc.ewc_loss(m, [f1, f2], [a1, a2], 3.0).item()
    assert both == pytest.approx(11.25)
    separate = ewc.ewc_loss(m, [f1], [a1], 3.0).item() + ewc.ewc_loss(m, [f2], [a2], 3.0).item()
    assert both == pytest.approx(separate)


def test_ewc_loss_gradient_matches_formula():
    m, (f1, a1), (f2, a2) = tiny()
    loss = ewc.ewc_loss(m, [f1, f2], [a1, a2], 3.0)
    assert loss.requires_grad, "penalty must be differentiable w.r.t. the model parameters"
    loss.backward()
    # d/dtheta = lam * sum_k F_k * (theta - A_k)
    assert torch.allclose(m.weight.grad, torch.tensor([[3.0, 9.0]], device=DEVICE))
    assert torch.allclose(m.bias.grad, torch.tensor([-3.0], device=DEVICE))


def test_ewc_loss_mismatched_lengths_raise():
    m, (f1, a1), (f2, _) = tiny()
    with pytest.raises(ValueError):
        ewc.ewc_loss(m, [f1, f2], [a1], 1.0)


# ---------------------------------------------------------------- train_sequential

@pytest.mark.parametrize("method", METHODS)
def test_train_sequential_returns_t_by_t_floats(spies, method):
    tasks, classes = fake_tasks("split", 3)
    acc = ewc.train_sequential(make_model(), tasks, classes, method, lam=1.0, epochs=1)
    assert isinstance(acc, list) and len(acc) == 3
    for row in acc:
        assert isinstance(row, list) and len(row) == 3
        assert all(isinstance(a, float) and 0.0 <= a <= 1.0 for a in row)


@pytest.mark.parametrize("bad", ["adam", "EWC", ""])
def test_train_sequential_bad_method_raises_before_training(spies, sgd_spy, bad):
    tasks, classes = fake_tasks("permuted", 2)
    model = make_model()
    before = params_of(model)
    with pytest.raises(ValueError):
        ewc.train_sequential(model, tasks, classes, bad, lam=1.0, epochs=1)
    assert sgd_spy == [] and spies.evals == [] and spies.ones == [] and spies.fisher == []
    assert all(torch.equal(p.detach(), before[n]) for n, p in model.named_parameters())


@pytest.mark.parametrize("n_classes", [1, 3])
def test_train_sequential_tasks_classes_length_mismatch_raises_before_training(spies, sgd_spy, n_classes):
    tasks, classes = fake_tasks("split", 3)
    model = make_model()
    before = params_of(model)
    with pytest.raises(ValueError):
        ewc.train_sequential(model, tasks[:2], classes[:n_classes], "ewc", lam=1.0, epochs=1)
    assert sgd_spy == [] and spies.evals == [] and spies.ones == [] and spies.fisher == []
    assert all(torch.equal(p.detach(), before[n]) for n, p in model.named_parameters())


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("method", METHODS)
def test_non_finite_loss_raises_before_any_step(spies, sgd_spy, monkeypatch, method, bad):
    tasks, classes = fake_tasks("permuted", 2)
    model = make_model()
    before = params_of(model)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy",
                        lambda *args, **kwargs: torch.tensor(bad, device=DEVICE))
    with pytest.raises(FloatingPointError, match="task 0"):
        ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1)
    assert all(opt.step_tasks == [] for opt in sgd_spy) and spies.evals == []
    assert all(torch.equal(p.detach(), before[n]) for n, p in model.named_parameters())


@pytest.mark.parametrize("method", ["l2", "ewc"])
def test_diverging_penalty_raises_instead_of_returning_garbage(spies, method):
    # all-ones Fisher (faked for "ewc" too); lr * lam = 1e4 >> 2, so the penalty blows up during task 1
    tasks, classes = fake_tasks("permuted", 2)
    with pytest.raises(FloatingPointError, match="task 1"):
        ewc.train_sequential(make_model(0), tasks, classes, method, lam=1e6, epochs=3, lr=1e-2)
    assert len(spies.evals) == 1  # task 0 finished and was evaluated; task 1 diverged


@pytest.mark.parametrize("method", ["l2", "ewc"])
def test_zero_epochs_still_appends_fisher_and_fills_matrix(spies, method):
    tasks, classes = fake_tasks("split", 3)
    acc = ewc.train_sequential(make_model(), tasks, classes, method, lam=1.0, epochs=0)
    assert len(acc) == 3 and all(len(row) == 3 for row in acc)
    assert len(spies.ones if method == "l2" else spies.fisher) == 3


@pytest.mark.parametrize("method,n_ones,n_fisher", [("sgd", 0, 0), ("l2", 3, 0), ("ewc", 0, 3)])
def test_one_fisher_per_task(spies, method, n_ones, n_fisher):
    tasks, classes = fake_tasks("split", 3)
    model = make_model()
    ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1)
    assert len(spies.ones) == n_ones
    assert len(spies.fisher) == n_fisher
    for k, call in enumerate(spies.ones + spies.fisher):
        assert call.k == k  # computed right after training task k, before evaluating it
        assert call.model is model


def test_ewc_fisher_uses_task_train_loader_and_classes(spies):
    tasks, classes = fake_tasks("split", 3)
    ewc.train_sequential(make_model(), tasks, classes, "ewc", lam=1.0, epochs=1)
    assert len(spies.fisher) == 3
    for k, call in enumerate(spies.fisher):
        assert call.loader is tasks[k][0]
        assert call.classes == classes[k]


@pytest.mark.parametrize("method", METHODS)
def test_penalty_sees_fisher_and_anchor_of_each_previous_task(spies, monkeypatch, method):
    calls = []
    real_ewc_loss = ewc.ewc_loss

    def spy(model, fishers, anchors, lam):
        calls.append(SimpleNamespace(k=len(spies.evals), fishers=list(fishers), anchors=list(anchors), lam=lam))
        return real_ewc_loss(model, fishers, anchors, lam)

    monkeypatch.setattr(ewc, "ewc_loss", spy)
    tasks, classes = fake_tasks("split", 3)
    ewc.train_sequential(make_model(), tasks, classes, method, lam=2.0, epochs=1)

    if method == "sgd":  # no penalty: ewc_loss not called, or called with nothing to penalise
        assert all(len(c.fishers) == 0 and len(c.anchors) == 0 for c in calls)
        return
    assert {c.k for c in calls} == {0, 1, 2}  # penalty added while training every task
    assert len(spies.evals) == 3
    for c in calls:
        assert len(c.fishers) == len(c.anchors) == c.k
        assert c.lam == 2.0
        for j in range(c.k):
            end_j = spies.evals[j].params
            assert set(c.anchors[j]) == set(end_j)
            assert all(torch.equal(c.anchors[j][n], end_j[n]) for n in end_j)  # snapshot taken after task j
            assert all(torch.equal(f, torch.ones_like(f)) for f in c.fishers[j].values())


@pytest.mark.parametrize("method", METHODS)
def test_rows_are_successive_evaluate_results_on_all_tasks(spies, method):
    tasks, classes = fake_tasks("split", 3)
    model = make_model()
    acc = ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1)
    assert len(spies.evals) == 3  # one evaluation after each task
    test_loaders = [te for _, te in tasks]
    for e in spies.evals:
        assert e.model is model
        assert len(e.loaders) == 3 and all(a is b for a, b in zip(e.loaders, test_loaders))
        assert e.classes == classes
    assert acc == [e.out for e in spies.evals]


def test_sgd_ignores_lam(spies):
    tasks, classes = fake_tasks("permuted", 2)
    finals = []
    for lam in (0.0, 1e6):
        model = make_model(0)  # also reseeds the global RNG -> identical DataLoader shuffling
        ewc.train_sequential(model, tasks, classes, "sgd", lam=lam, epochs=1, lr=1e-2)
        finals.append(params_of(model))
    assert all(torch.equal(finals[0][n], finals[1][n]) for n in finals[0])


@pytest.mark.parametrize("method", METHODS)
def test_training_changes_params(spies, method):
    tasks, classes = fake_tasks("permuted", 2)
    model = make_model()
    before = params_of(model)
    ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1, lr=1e-2)
    after = params_of(model)
    assert all(torch.isfinite(v).all() for v in after.values())
    assert all(not torch.equal(after[n], before[n]) for n in before)


@pytest.mark.parametrize("method", METHODS)
def test_fresh_sgd_optimizer_per_task(spies, sgd_spy, method):
    tasks, classes = fake_tasks("split", 3)
    model = make_model()
    ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=2, lr=0.05)
    assert len(sgd_spy) == 3
    model_ids = {id(p) for p in model.parameters()}
    for k, opt in enumerate(sgd_spy):
        assert opt.defaults["lr"] == 0.05
        assert {id(p) for g in opt.param_groups for p in g["params"]} == model_ids
        # optimizer k does all the steps of task k: one per batch, `epochs` passes over the train loader
        assert opt.step_tasks == [k] * (2 * len(tasks[k][0]))


@pytest.mark.parametrize("method", METHODS)
def test_training_forward_in_train_mode_on_device(spies, method):
    tasks, classes = fake_tasks("permuted", 2)
    model = make_model()
    model.eval()  # train_sequential must switch to train mode itself
    seen = []
    model.register_forward_hook(
        lambda m, inp, out: seen.append((torch.is_grad_enabled(), m.training, inp[0].device.type)))
    ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1)
    train_fwd = [s for s in seen if s[0]]
    assert train_fwd, "no forward pass with grad enabled: the model was not trained"
    assert all(training for _, training, _ in train_fwd)
    assert all(dev == torch.device(DEVICE).type for _, _, dev in train_fwd)


@pytest.mark.parametrize("method", METHODS)
def test_training_loss_masks_logits_to_current_task_classes(spies, method):
    tasks, classes = fake_tasks("split", 3)  # classes [[0, 1], [2, 3], [4, 5]]
    model = make_model()
    start = params_of(model)
    ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1, lr=1e-2)
    assert len(spies.evals) == 3
    for k, cls in enumerate(classes):
        end = spies.evals[k].params
        # the mask gives exactly zero CE gradient to output units outside task_classes[k];
        # for l2/ewc the penalty may still pull units of earlier tasks, so only never-trained units are checked
        frozen = [c for c in range(10) if c not in cls and (method == "sgd" or all(c not in p for p in classes[:k]))]
        assert all(torch.isfinite(v).all() for v in end.values())
        for key in ("5.weight", "5.bias"):
            assert torch.equal(end[key][frozen], start[key][frozen])
            assert all(not torch.equal(end[key][c], start[key][c]) for c in cls)
        start = end


@pytest.mark.parametrize("method", ["l2", "ewc"])
def test_penalty_keeps_params_closer_to_previous_anchor_than_sgd(spies, method):
    # all-ones Fisher (faked for "ewc" too); lr * lam = 0.5 < 2 keeps SGD on the quadratic penalty stable
    tasks, classes = fake_tasks("permuted", 2)

    def drift_from_task0_anchor(m):
        model = make_model(0)
        spies.evals.clear()
        ewc.train_sequential(model, tasks, classes, m, lam=50.0, epochs=2, lr=1e-2)
        assert len(spies.evals) == 2
        anchor = spies.evals[0].params  # parameters right after task 0
        return sum(((p.detach() - anchor[n]) ** 2).sum().item() for n, p in model.named_parameters())

    d_sgd = drift_from_task0_anchor("sgd")
    d_pen = drift_from_task0_anchor(method)
    assert d_sgd > 0
    assert d_pen < 0.5 * d_sgd


# ---------------------------------------------------------------- with the real fisher.py / eval.py (no fakes)

@pytest.mark.parametrize("method, source", [("l2", "ones_fisher"), ("ewc", "compute_fisher")])
def test_end_to_end_with_real_fisher_and_evaluate(monkeypatch, method, source):
    """The Fisher returned by the real fisher.py function after task 0 is exactly what the penalty sees on
    every step of task 1, and the last row of acc equals the real eval.evaluate on the final model."""
    import eval as eval_mod
    import fisher

    tasks, classes = fake_tasks("split", 2)
    made, seen_by_penalty = [], []
    real_fisher_fn = getattr(fisher, source)
    real_ewc_loss = ewc.ewc_loss

    def recording_fisher(*args, **kwargs):
        F = real_fisher_fn(*args, **kwargs)
        made.append(F)
        return F

    def recording_ewc_loss(model, fishers, anchors, lam):
        seen_by_penalty.append(list(fishers))
        return real_ewc_loss(model, fishers, anchors, lam)

    monkeypatch.setattr(ewc, source, recording_fisher)
    monkeypatch.setattr(ewc, "ewc_loss", recording_ewc_loss)
    model = make_model(0)
    acc = ewc.train_sequential(model, tasks, classes, method, lam=1.0, epochs=1, lr=1e-2)

    assert len(acc) == 2 and all(len(row) == 2 for row in acc)
    assert len(made) == 2  # one Fisher per task
    for F in made:
        assert set(F) == {n for n, _ in model.named_parameters()}
        assert all(torch.isfinite(v).all() and (v >= 0).all() for v in F.values())
    is_all_ones = all(torch.equal(v, torch.ones_like(v)) for v in made[0].values())
    assert is_all_ones == (method == "l2")  # the real compute_fisher is not the L2 constant
    task1_calls = [f for f in seen_by_penalty if len(f) == 1]
    assert len(task1_calls) == len(tasks[1][0])  # one penalty per batch of task 1 (epochs=1)
    assert all(f[0] is made[0] for f in task1_calls)
    assert acc[-1] == eval_mod.evaluate(model, [te for _, te in tasks], classes)
