"""MNIST task construction (owner: Quân)."""
from typing import Literal

from common import DATA_DIR, TaskLoaders
import torch
from torch.utils.data import DataLoader, Dataset, Subset

# Offset so the train/val split generator never shares a seed with the pixel-permutation generators
# (those use seed + task_index).
_SPLIT_SEED_OFFSET = 1_000_000


class _PixelPermutedDataset(Dataset):
    """Applies a fixed pixel permutation to every image of `base`."""

    def __init__(self, base: Dataset, permutation: torch.Tensor):
        self.base = base
        self.permutation = permutation

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        image = image.reshape(-1)[self.permutation].reshape(1, 28, 28)
        return image, label


def _holdout_split(indices: torch.Tensor, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Deterministically split `indices` into (train_idx, val_idx), disjoint, sorted.

    n_val = round(len(indices) * val_frac); the permutation comes from torch.Generator().manual_seed(seed),
    so the same (indices, val_frac, seed) always gives the same split, independent of the global RNG.
    """
    n = len(indices)
    n_val = round(n * val_frac)
    if not 1 <= n_val < n:
        raise ValueError(f"val_frac={val_frac} gives {n_val} validation images out of {n}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    val = indices[perm[:n_val]].sort().values.tolist()
    train = indices[perm[n_val:]].sort().values.tolist()
    return train, val


def _build_tasks(train_set, test_set, kind: str, task_classes: list[list[int]], batch_size: int,
                 seed: int, holdout: str, val_frac: float) -> list[TaskLoaders]:
    """Task construction on already-loaded datasets (both need a `.targets` tensor). No I/O."""
    tasks: list[TaskLoaders] = []
    for task_index, classes in enumerate(task_classes):
        if kind == "split":
            train_idx = torch.where(torch.isin(train_set.targets, torch.tensor(classes)))[0]
            if holdout == "val":
                tr, va = _holdout_split(train_idx, val_frac, seed + _SPLIT_SEED_OFFSET + task_index)
                task_train, task_eval = Subset(train_set, tr), Subset(train_set, va)
            else:
                test_idx = torch.where(torch.isin(test_set.targets, torch.tensor(classes)))[0].tolist()
                task_train, task_eval = Subset(train_set, train_idx.tolist()), Subset(test_set, test_idx)
        else:
            # Task 0 is permuted too. The same task-specific permutation is shared by train and eval.
            generator = torch.Generator().manual_seed(seed + task_index)
            permutation = torch.randperm(28 * 28, generator=generator)
            if holdout == "val":
                # same split for every task (depends only on seed), validation images never in train
                tr, va = _holdout_split(torch.arange(len(train_set)), val_frac, seed + _SPLIT_SEED_OFFSET)
                task_train = _PixelPermutedDataset(Subset(train_set, tr), permutation)
                task_eval = _PixelPermutedDataset(Subset(train_set, va), permutation)
            else:
                task_train = _PixelPermutedDataset(train_set, permutation)
                task_eval = _PixelPermutedDataset(test_set, permutation)

        tasks.append((
            DataLoader(task_train, batch_size=batch_size, shuffle=True),
            DataLoader(task_eval, batch_size=batch_size, shuffle=False),
        ))
    return tasks


def get_tasks(kind: Literal["split", "permuted"], n_tasks: int, batch_size: int = 128, seed: int = 0,
              holdout: Literal["test", "val"] = "test",
              val_frac: float = 0.1) -> tuple[list[TaskLoaders], list[list[int]]]:
    """Build the continual-learning task sequence.

    Input:  kind "split" | "permuted"; n_tasks (split: <= 5); batch_size; seed;
            holdout "test" | "val"; val_frac (only used when holdout == "val", must be in (0, 1)).
    Output: (tasks, task_classes)
      tasks: list of length n_tasks of (train_loader, eval_loader). Batches on CPU:
             x float32 (B,1,28,28) in [0,1], y int64 (B,) original digit labels 0-9.
      task_classes: list of length n_tasks; split -> [[0,1],[2,3],...]; permuted -> [list(range(10))]*n_tasks.

    Spec: MNIST via torchvision (ToTensor only, no normalization), stored in DATA_DIR.
    split: task k = digits 2k, 2k+1.
    permuted: task k permutes the 784 pixels with torch.Generator().manual_seed(seed+k); same permutation for
    train and eval; task 0 is ALSO permuted.
    Train loader shuffle=True, eval loader shuffle=False.

    holdout="test" (default): eval_loader = MNIST test set of the task, train_loader = FULL train set of the task
    (same behaviour as before).
    holdout="val": the task's train images are split into train (1 - val_frac) and validation (val_frac);
    train_loader = the train part, eval_loader = the validation part. The MNIST test set is NOT used.
      - The split is fixed by `seed` (torch.Generator), so it is identical for every method / call with the same
        seed. Split: done per task, only on that task's digits. Permuted: one split of all 60000 train images,
        shared by all tasks; validation uses the same pixel permutation as that task's train data.
      - Train and validation never share an image; n_val = round(n * val_frac).
      - Results from holdout="val" must be stored apart from test results (results/val/) and should record
        "holdout" in save_result's params, because the file name does not contain it.
    """
    if kind == "split":
        if not 1 <= n_tasks <= 5:
            raise ValueError(f"split supports 1..5 tasks, got {n_tasks}")
        task_classes = [[2 * k, 2 * k + 1] for k in range(n_tasks)]
    elif kind == "permuted":
        if n_tasks < 1:
            raise ValueError(f"permuted requires at least 1 task, got {n_tasks}")
        task_classes = [list(range(10)) for _ in range(n_tasks)]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    if holdout not in ("test", "val"):
        raise ValueError(f"holdout must be 'test' or 'val', got {holdout!r}")
    if holdout == "val" and not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")

    # Keep torchvision lazy: importing this module should not require it unless
    # the real MNIST data path is used.
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)

    tasks = _build_tasks(train_set, test_set, kind, task_classes, batch_size, seed, holdout, val_frac)
    return tasks, task_classes