"""EWC penalty and sequential training loop (owner: Kiệt).

Conventions: batches on CPU (x float32 (B,1,28,28) in [0,1], y int64 (B,)); model, Fisher and anchors on DEVICE.
Params = dict[str, Tensor] keyed by model.named_parameters() names.
AccMatrix: T x T floats in [0,1]; acc[t][j] = accuracy on task j after training task t (j>t also measured).
"""
import torch
from torch import nn
from typing import Literal

from common import DEVICE, AccMatrix, Params, TaskLoaders


def snapshot(model: nn.Module) -> Params:
    """Anchor copy of the current parameters.

    Input:  model on DEVICE.
    Output: Params with the same keys/shapes as model.named_parameters(), on DEVICE.

    Real spec: {n: p.detach().clone()}; values equal the current parameters and are independent copies
    (changing the model afterwards does not change the snapshot).

    STUB: returns all-zeros Params.
    """
    # TODO(Kiệt): real implementation
    return {n: torch.zeros_like(p).detach() for n, p in model.named_parameters()}


def ewc_loss(model: nn.Module, fishers: list[Params], anchors: list[Params], lam: float) -> torch.Tensor:
    """Quadratic penalty over all previous tasks (penalty only, no task loss).

    Input:  model on DEVICE; fishers[k], anchors[k] = Params of previous task k (same length); lam >= 0.
    Output: float32 tensor of shape () on DEVICE.

    Real spec: (lam/2) * sum_k sum_n sum_i F_k[n]_i * (theta_n,i - A_k[n]_i)**2;
    exactly 0. for empty lists; gradient flows to the model parameters.

    STUB: returns torch.tensor(0.0, device=DEVICE).
    """
    # TODO(Kiệt): real implementation
    return torch.tensor(0.0, device=DEVICE)


def train_sequential(model: nn.Module, tasks: list[TaskLoaders], task_classes: list[list[int]],
                     method: Literal["sgd", "l2", "ewc"], lam: float, epochs: int, lr: float = 1e-3) -> AccMatrix:
    """Train on the tasks one after another and record the accuracy matrix.

    Input:  model on DEVICE; tasks = list of T (train_loader, test_loader); task_classes = list of T label lists;
            method "sgd" | "l2" | "ewc"; lam (ignored for "sgd"); epochs per task; lr.
    Output: AccMatrix T x T, floats in [0,1], acc[t][j] = accuracy on task j after training task t (no None).
    Raises: ValueError if method is not one of "sgd", "l2", "ewc".

    Real spec: per task k a fresh torch.optim.SGD(lr);
    loss = CrossEntropy(mask_logits(model(x), task_classes[k]), y) + ewc_loss(model, fishers, anchors, lam)
    (no penalty for "sgd"); after each task append (ones_fisher | compute_fisher, snapshot) for "l2" / "ewc",
    then evaluate on ALL T tasks: evaluate(model, [te for _, te in tasks], task_classes).

    STUB: validates method, returns [[0.1]*T for _ in range(T)].
    """
    # TODO(Kiệt): real implementation
    if method not in ("sgd", "l2", "ewc"):
        raise ValueError(f"unknown method {method!r}")
    T = len(tasks)
    return [[0.1] * T for _ in range(T)]
