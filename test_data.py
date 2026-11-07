"""Tests for the holdout="val" split in data.py (owner: Quân). Fake MNIST, no network, CPU only.
Run: pytest -q test_data.py"""
import pytest
import torch
from torch.utils.data import Dataset

from data import _build_tasks, _holdout_split, get_tasks

N_TRAIN, N_TEST = 1000, 200


class FakeMNIST(Dataset):
    """Random images (so every image has a distinct pixel sum) with digit labels i % 10."""

    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.X = torch.rand(n, 1, 28, 28, generator=g)
        self.targets = torch.arange(n) % 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.X[i], self.targets[i]


TRAIN, TEST = FakeMNIST(N_TRAIN, 1), FakeMNIST(N_TEST, 2)
# Pixel permutation keeps the sum -> recover the image id. float64: in float32 the summation order changes
# the result by ~1e-5, enough to confuse two images of the 1000.
SUMS = TRAIN.X.double().sum(dim=(1, 2, 3))


def build(kind, n_tasks=2, seed=0, holdout="val", val_frac=0.1):
    classes = ([[2 * k, 2 * k + 1] for k in range(n_tasks)] if kind == "split"
               else [list(range(10))] * n_tasks)
    return _build_tasks(TRAIN, TEST, kind, classes, 32, seed, holdout, val_frac), classes


def ids(loader):
    out = []
    for x, _ in loader:
        out += (x.double().sum(dim=(1, 2, 3))[:, None] - SUMS[None]).abs().argmin(dim=1).tolist()
    return out


@pytest.mark.parametrize("kind", ["split", "permuted"])
def test_val_disjoint_and_sizes(kind):
    tasks, classes = build(kind)
    for (tr, va), cls in zip(tasks, classes):
        tr_ids, va_ids = ids(tr), ids(va)
        assert not set(tr_ids) & set(va_ids)
        assert len(tr_ids) == len(set(tr_ids)) and len(va_ids) == len(set(va_ids))
        pool = [i for i in range(N_TRAIN) if int(TRAIN.targets[i]) in cls]
        assert set(tr_ids) | set(va_ids) == set(pool)          # nothing lost, nothing from outside the task
        assert len(va_ids) == round(len(pool) * 0.1)
        assert len(tr_ids) == len(pool) - len(va_ids)


@pytest.mark.parametrize("kind", ["split", "permuted"])
def test_val_deterministic_by_seed(kind):
    a, b, c = build(kind, seed=3), build(kind, seed=3), build(kind, seed=4)
    va = lambda r: sorted(ids(r[0][0][1]))
    assert va(a) == va(b)
    assert va(a) != va(c)


def test_split_val_only_task_digits():
    tasks, classes = build("split", n_tasks=3)
    for (tr, va), cls in zip(tasks, classes):
        for loader in (tr, va):
            assert all(int(y) in cls for _, ys in loader for y in ys)


def test_permuted_val_uses_task_permutation():
    tasks, _ = build("permuted", n_tasks=2, seed=5)
    for k, (_, va) in enumerate(tasks):
        perm = torch.randperm(784, generator=torch.Generator().manual_seed(5 + k))
        x = next(iter(va))[0][0]
        i = int((x.double().sum() - SUMS).abs().argmin())
        assert torch.equal(x.reshape(-1), TRAIN.X[i].reshape(-1)[perm])


def test_holdout_test_unchanged():
    tasks, _ = build("split", holdout="test")
    tr, te = tasks[0]
    assert len(tr.dataset) == int(torch.isin(TRAIN.targets, torch.tensor([0, 1])).sum())
    assert len(te.dataset) == int(torch.isin(TEST.targets, torch.tensor([0, 1])).sum())
    tasks, _ = build("permuted", holdout="test")
    assert len(tasks[0][0].dataset) == N_TRAIN and len(tasks[0][1].dataset) == N_TEST


def test_holdout_split_helper():
    idx = torch.arange(50, 150)
    t1, v1 = _holdout_split(idx, 0.2, 7)
    t2, v2 = _holdout_split(idx, 0.2, 7)
    assert (t1, v1) == (t2, v2) and len(v1) == 20 and not set(t1) & set(v1)
    assert sorted(t1 + v1) == idx.tolist()
    with pytest.raises(ValueError):
        _holdout_split(idx, 0.0, 0)


@pytest.mark.parametrize("kwargs", [{"holdout": "dev"}, {"holdout": "val", "val_frac": 0.0},
                                    {"holdout": "val", "val_frac": 1.0}])
def test_invalid_args(kwargs):
    with pytest.raises(ValueError):
        get_tasks("split", 2, **kwargs)   # raises before touching torchvision / network