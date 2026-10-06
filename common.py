"""Shared constants, type aliases, model factory and logit masking (owner: Kiệt).

Conventions used across the whole project:
- x: float32 tensor (B,1,28,28), values in [0,1] (image batch).
- y: int64 tensor (B,), original digit labels 0-9.
- logits: float tensor (B,10).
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
from typing import Any, Literal

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
ROOT: str = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
DATA_DIR: str = os.path.join(ROOT, "data")
RESULTS_DIR: str = os.path.join(ROOT, "results")

Params = dict[str, torch.Tensor]
TaskLoaders = tuple[DataLoader, DataLoader]
AccMatrix = list[list[float]]


def make_model(seed: int = 0) -> nn.Module:
    """Build the shared MLP 784 -> 400 -> 400 -> 10 (ReLU), on DEVICE.

    Input:  seed (int) used for weight initialisation.
    Output: nn.Module mapping x float32 (B,1,28,28) in [0,1] -> logits (B,10).
            Parameter names/shapes (must never change, every other module relies on them):
            "1.weight"(400,784) "1.bias"(400,) "3.weight"(400,400) "3.bias"(400,) "5.weight"(10,400) "5.bias"(10,).

    Real spec: Sequential(Flatten(), Linear(784,400), ReLU(), Linear(400,400), ReLU(), Linear(400,10)).to(DEVICE),
    with torch.manual_seed(seed) called before construction so that make_model(s) is deterministic:
    same seed -> identical parameters, different seeds -> different parameters.

    STUB: correct architecture, but no seeding.
    """
    # TODO(Kiệt): real implementation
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

    Input:  logits float tensor (B,10); classes list[int] of allowed digit labels (0-9).
    Output: float tensor (B,10), same dtype/device as logits.

    Real spec: same shape (B,10); columns not in `classes` set to -inf; NOT in-place (input untouched);
    gradient preserved through the kept columns.

    STUB: returns logits unchanged.
    """
    # TODO(Kiệt): real implementation
    return logits
