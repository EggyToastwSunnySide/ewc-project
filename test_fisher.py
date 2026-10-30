"""Tests for fisher.py (Task 2). Run: pytest test_fisher.py -q
Synthetic data only, no MNIST needed. Runs on both CPU and GPU."""
import torch
import pytest
from torch.utils.data import DataLoader, TensorDataset

from common import make_model, mask_logits, DEVICE
from fisher import compute_fisher, ones_fisher

ALL = list(range(10))


def _loader(n, batch_size=64, seed=0, x=None, y=None):
    g = torch.Generator().manual_seed(seed)
    if x is None:
        x = torch.rand(n, 1, 28, 28, generator=g)
    if y is None:
        y = torch.randint(0, 10, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def _params(model):
    return dict(model.named_parameters())


# ---------- Spec checks ----------

def test_keys_shape_dtype_device_nonneg():
    model = make_model(0)
    F = compute_fisher(model, _loader(64), ALL, n_samples=32)
    P = _params(model)
    assert set(F) == set(P)
    for n, p in P.items():
        assert F[n].shape == p.shape, n
        assert F[n].dtype == torch.float32, n
        assert F[n].device == p.device, f"{n}: {F[n].device} vs {p.device}"
        assert not F[n].requires_grad, f"{n} is not detached"
        assert F[n].min() >= 0, n


def test_no_grad_left_and_params_unchanged():
    model = make_model(0)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    compute_fisher(model, _loader(64), ALL, n_samples=32)
    for n, p in model.named_parameters():
        assert p.grad is None, f"{n}.grad left behind"
        assert torch.equal(p.detach(), before[n]), f"{n} was modified"


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_mode_restored(mode):
    model = make_model(0)
    getattr(model, mode)()
    compute_fisher(model, _loader(32), ALL, n_samples=16)
    assert model.training == (mode == "train")


# ---------- Correctness ----------

def _exact_fisher_one_image(model, x, classes):
    """F = sum_y p(y|x) * grad(-log p(y|x))^2, computed exactly for one image."""
    x = x.unsqueeze(0).to(DEVICE)
    probs = torch.softmax(mask_logits(model(x), classes), dim=1)[0].detach()
    F = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for c in classes:
        model.zero_grad()
        logp = torch.log_softmax(mask_logits(model(x), classes), dim=1)[0, c]
        (-logp).backward()
        for n, p in model.named_parameters():
            F[n] += probs[c] * p.grad.detach() ** 2
    model.zero_grad(set_to_none=True)
    return F


def test_matches_exact_expectation_and_divides_by_used_count():
    """1500 copies of one image, n_samples=3000 > dataset size.
    Checks per-sample squaring, splitting batches into single images,
    and dividing by 1500 (images used), not 3000."""
    torch.manual_seed(0)
    model = make_model(0)
    x1 = torch.rand(1, 28, 28)
    exact = _exact_fisher_one_image(model, x1, ALL)
    loader = _loader(1500, x=x1.expand(1500, 1, 28, 28).clone(),
                     y=torch.zeros(1500, dtype=torch.long))
    F = compute_fisher(model, loader, ALL, n_samples=3000)
    for n in ["1.weight", "5.weight", "5.bias"]:
        rel = ((F[n].sum() - exact[n].sum()) / exact[n].sum()).abs().item()
        assert rel < 0.1, f"{n}: off by {rel:.1%} from the exact value"


def test_uses_sampled_labels_not_true_labels():
    model = make_model(0)
    x = torch.rand(40, 1, 28, 28)
    torch.manual_seed(123)
    F_a = compute_fisher(model, _loader(40, x=x, y=torch.zeros(40, dtype=torch.long)), ALL, 40)
    torch.manual_seed(123)
    F_b = compute_fisher(model, _loader(40, x=x, y=torch.full((40,), 7)), ALL, 40)
    for n in F_a:
        assert torch.allclose(F_a[n], F_b[n]), f"{n}: result depends on true labels"


def test_respects_n_samples():
    """With n_samples=10, images after the 10th must not affect the result."""
    model = make_model(0)
    x = torch.rand(100, 1, 28, 28)
    torch.manual_seed(7)
    F_full = compute_fisher(model, _loader(100, x=x, batch_size=8), ALL, n_samples=10)
    torch.manual_seed(7)
    F_first = compute_fisher(model, _loader(10, x=x[:10], batch_size=8), ALL, n_samples=10)
    for n in F_full:
        assert torch.allclose(F_full[n], F_first[n]), n


def test_split_mask_zeroes_other_class_rows():
    """classes=[2,3]: output-layer rows of other classes must be zero."""
    model = make_model(0)
    F = compute_fisher(model, _loader(64), [2, 3], n_samples=64)
    others = [c for c in ALL if c not in (2, 3)]
    assert F["5.weight"][others].abs().max() == 0
    assert F["5.bias"][others].abs().max() == 0
    assert F["5.weight"][[2, 3]].sum() > 0


# ---------- Edge cases ----------

def test_rejects_nonpositive_n_samples():
    model = make_model(0)
    with pytest.raises(ValueError):
        compute_fisher(model, _loader(16), ALL, n_samples=0)


def test_rejects_empty_loader():
    model = make_model(0)
    with pytest.raises(ValueError):
        compute_fisher(model, _loader(0), ALL, n_samples=10)


def test_works_inside_no_grad():
    model = make_model(0)
    with torch.no_grad():
        F = compute_fisher(model, _loader(16), ALL, n_samples=8)
    assert F["5.weight"].sum() > 0


def test_mode_restored_on_error():
    """An error mid-call (empty classes -> mask_logits raises) must still
    restore train/eval mode and leave no .grad behind."""
    model = make_model(0)
    model.train()
    with pytest.raises(ValueError):
        compute_fisher(model, _loader(16), [], n_samples=8)
    assert model.training
    for n, p in model.named_parameters():
        assert p.grad is None, f"{n}.grad left behind"


# ---------- ones_fisher ----------

def test_ones_fisher():
    model = make_model(0)
    F = ones_fisher(model)
    P = _params(model)
    assert set(F) == set(P)
    for n, p in P.items():
        assert F[n].shape == p.shape and F[n].device == p.device
        assert not F[n].requires_grad, n
        assert torch.all(F[n] == 1), n