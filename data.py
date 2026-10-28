"""MNIST task construction (owner: Quân)."""
from typing import Literal

from common import DATA_DIR, TaskLoaders
import torch
from torch.utils.data import DataLoader, Dataset, Subset


def get_tasks(kind: Literal["split", "permuted"], n_tasks: int, batch_size: int = 128,
              seed: int = 0) -> tuple[list[TaskLoaders], list[list[int]]]:
    """Build the continual-learning task sequence.

    Input:  kind "split" | "permuted"; n_tasks (split: <= 5); batch_size; seed.
    Output: (tasks, task_classes)
      tasks: list of length n_tasks of (train_loader, test_loader). Batches on CPU:
             x float32 (B,1,28,28) in [0,1], y int64 (B,) original digit labels 0-9.
      task_classes: list of length n_tasks; split -> [[0,1],[2,3],...]; permuted -> [list(range(10))]*n_tasks.

    Real spec: MNIST via torchvision (ToTensor only, no normalization), stored in DATA_DIR.
    split: task k = digits 2k, 2k+1.
    permuted: task k permutes the 784 pixels with torch.Generator().manual_seed(seed+k); same permutation for
    train and test; task 0 is ALSO permuted.
    Train loader shuffle=True, test loader shuffle=False.

    Loads MNIST from DATA_DIR and returns one pair of data loaders per task.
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

    # Keep torchvision lazy: importing this module should not require it unless
    # the real MNIST data path is used.
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)

    class _PixelPermutedDataset(Dataset):
        def __init__(self, base: Dataset, permutation: torch.Tensor):
            self.base = base
            self.permutation = permutation

        def __len__(self):
            return len(self.base)

        def __getitem__(self, index):
            image, label = self.base[index]
            image = image.reshape(-1)[self.permutation].reshape(1, 28, 28)
            return image, label

    tasks: list[TaskLoaders] = []
    for task_index, classes in enumerate(task_classes):
        if kind == "split":
            train_targets = train_set.targets
            test_targets = test_set.targets
            train_indices = torch.where(torch.isin(train_targets, torch.tensor(classes)))[0].tolist()
            test_indices = torch.where(torch.isin(test_targets, torch.tensor(classes)))[0].tolist()
            task_train = Subset(train_set, train_indices)
            task_test = Subset(test_set, test_indices)
        else:
            # Task 0 is permuted too. The same task-specific permutation is
            # shared by its train and test datasets.
            generator = torch.Generator().manual_seed(seed + task_index)
            permutation = torch.randperm(28 * 28, generator=generator)
            task_train = _PixelPermutedDataset(train_set, permutation)
            task_test = _PixelPermutedDataset(test_set, permutation)

        tasks.append((
            DataLoader(task_train, batch_size=batch_size, shuffle=True),
            DataLoader(task_test, batch_size=batch_size, shuffle=False),
        ))

    return tasks, task_classes
