"""Fisher information estimates (owner: Hưng).

Params = dict[str, Tensor] keyed by model.named_parameters() names, same shapes, float32, on DEVICE.
Loader batches live on CPU: x float32 (B,1,28,28) in [0,1], y int64 (B,).
"""
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import Params, mask_logits


def compute_fisher(model: nn.Module, loader: DataLoader, classes: list[int], n_samples: int = 1000) -> Params:
    """Diagonal Fisher information of the current task.

    Input:  model on DEVICE; loader of CPU batches; classes = digit labels of this task; n_samples = max images used.
    Output: Params with the same keys/shapes as model.named_parameters(), float32, >= 0, detached, on DEVICE.

    Real spec: for each image ONE AT A TIME (batch size 1): logits = mask_logits(model(x), classes);
    sample y ~ softmax(logits) from the model itself (NOT the true label); loss = -log p(y); backward;
    accumulate grad**2; divide by the number of images used (<= n_samples).
    Leave no .grad on the model (p.grad is None afterwards); restore the original train/eval mode.

    STUB: returns all-zeros Params.
    """
    # TODO(Hưng): real implementation
    return {n: torch.zeros_like(p).detach() for n, p in model.named_parameters()}


def ones_fisher(model: nn.Module) -> Params:
    """Constant Fisher for the L2 baseline.

    Input:  model on DEVICE.
    Output: Params with the same keys/shapes as model.named_parameters(), float32, on DEVICE.

    Real spec: {n: torch.ones_like(p).detach()} (every entry equals 1).

    STUB: returns all-zeros Params.
    """
    # TODO(Hưng): real implementation
    return {n: torch.zeros_like(p).detach() for n, p in model.named_parameters()}
