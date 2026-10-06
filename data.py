"""MNIST task construction (owner: Quân)."""
from typing import Literal

from common import DATA_DIR, TaskLoaders
from fakes import fake_tasks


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

    STUB: returns fake_tasks(kind, n_tasks, batch_size, seed).
    """
    # TODO(Quân): real implementation (import torchvision inside this function when implementing)
    return fake_tasks(kind, n_tasks, batch_size, seed)
