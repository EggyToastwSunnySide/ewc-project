"""Shared constants, type aliases, model factory and logit masking (owner: Kiệt).

Conventions used across the whole project:
- x: float32 tensor (B,1,28,28), values in [0,1] (image batch).
- y: int64 tensor (B,), original digit labels 0-9.
- logits: float32 tensor (B,10).
- Params = dict[str, Tensor] keyed by model.named_parameters() names:
  "1.weight"(400,784) "1.bias"(400,) "3.weight"(400,400) "3.bias"(400,) "5.weight"(10,400) "5.bias"(10,).
- AccMatrix: T x T list of floats in [0,1]; acc[t][j] = accuracy on task j after training task t.
  Cells j>t are also measured, never None.
- Batches live on CPU; model, Fisher and anchors live on DEVICE.
"""
import os
import torch
from torch import nn
from torch.utils.data import DataLoader

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

ROOT: str = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
DATA_DIR: str = os.path.join(ROOT, "data")        # MNIST
RESULTS_DIR: str = os.path.join(ROOT, "results")  # result JSON files

Params = dict[str, torch.Tensor]             # parameter name -> tensor (Fisher, anchors)
TaskLoaders = tuple[DataLoader, DataLoader]  # (train_loader, test_loader) of one task
AccMatrix = list[list[float]]                # T x T, entries in [0, 1]


def make_model(seed: int = 0) -> nn.Module:
    """Build the shared MLP 784 -> 400 -> 400 -> 10 (ReLU), on DEVICE.

    Input:  seed (int). torch.manual_seed(seed) is called first, so this resets the global RNG on purpose:
            same seed -> identical parameters, different seeds -> different parameters.
    Output: nn.Module mapping x float32 (B,1,28,28) in [0,1] -> logits float32 (B,10).
            Parameter names/shapes (478,410 parameters in total; Fisher/anchor dicts are keyed by these names):
            "1.weight"(400,784) "1.bias"(400,) "3.weight"(400,400) "3.bias"(400,) "5.weight"(10,400) "5.bias"(10,).
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 400),
        nn.ReLU(),
        nn.Linear(400, 400),
        nn.ReLU(),
        nn.Linear(400, 10),
    ).to(DEVICE)


def mask_logits(logits: torch.Tensor, classes: list[int]) -> torch.Tensor:
    """Restrict logits to the classes of the current task.

    Input:  logits float tensor (B,10); classes = non-empty list of digits 0-9 of the current task, e.g. [2,3].
    Output: NEW float tensor (B,10), same dtype/device: columns in `classes` unchanged, all others -inf.
            `logits` is not modified in place; gradient flows to the kept columns.
            With classes = list(range(10)) the result equals `logits`.
    Raises: ValueError if `classes` is empty or contains a value outside 0..9
            (an all -inf row would produce NaN downstream).
    """
    if not classes or any(c not in range(10) for c in classes):
        raise ValueError(f"classes must be a non-empty list of digits 0-9, got {classes!r}")
    m = torch.full_like(logits, float("-inf"))
    m[:, classes] = 0
    return logits + m
