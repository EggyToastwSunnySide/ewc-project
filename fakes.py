"""Fake task loaders for tests (owner: Kiệt). Real code: test scaffolding, not a deliverable.

Same format as data.get_tasks: x float32 (B,1,28,28) in [0,1] on CPU, y int64 (B,) digit labels 0-9.
"""
import torch
from torch.utils.data import DataLoader, TensorDataset
from typing import Literal

from common import TaskLoaders

N_TRAIN = 256
N_TEST = 128


def fake_tasks(kind: Literal["split", "permuted"] = "permuted", n_tasks: int = 2, batch_size: int = 32,
               seed: int = 0) -> tuple[list[TaskLoaders], list[list[int]]]:
    """Random data shaped exactly like get_tasks output.

    Output: (tasks, task_classes)
      tasks: list of length n_tasks of (train_loader, test_loader); 256 train / 128 test samples per task.
             Train loader shuffle=True, test loader shuffle=False.
      task_classes: split -> [[0,1],[2,3],...] (n_tasks <= 5), y drawn only from the task's classes;
                    permuted -> [list(range(10))]*n_tasks, y in 0..9.
    """
    if kind == "split":
        if not 1 <= n_tasks <= 5:
            raise ValueError(f"split supports 1..5 tasks, got {n_tasks}")
        task_classes = [[2 * k, 2 * k + 1] for k in range(n_tasks)]
    elif kind == "permuted":
        task_classes = [list(range(10))] * n_tasks
    else:
        raise ValueError(f"unknown kind {kind!r}")

    g = torch.Generator().manual_seed(seed)

    def make_set(n: int, classes: list[int]) -> TensorDataset:
        x = torch.rand(n, 1, 28, 28, generator=g)
        idx = torch.randint(0, len(classes), (n,), generator=g)
        y = torch.tensor(classes, dtype=torch.int64)[idx]
        return TensorDataset(x, y)

    tasks = [
        (DataLoader(make_set(N_TRAIN, cls), batch_size=batch_size, shuffle=True),
         DataLoader(make_set(N_TEST, cls), batch_size=batch_size, shuffle=False))
        for cls in task_classes
    ]
    return tasks, task_classes
