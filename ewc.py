"""EWC penalty and sequential training loop (owner: Kiệt).

Conventions: batches on CPU (x float32 (B,1,28,28) in [0,1], y int64 (B,)); model, Fisher and anchors on DEVICE.
Params = dict[str, Tensor] keyed by model.named_parameters() names.
AccMatrix: T x T floats in [0,1]; acc[t][j] = accuracy on task j after training task t (j>t also measured).
"""
import torch
from torch import nn
from typing import Literal

from common import DEVICE, AccMatrix, Params, TaskLoaders, mask_logits
from eval import evaluate
from fisher import compute_fisher, ones_fisher


def snapshot(model: nn.Module) -> Params:
    """Anchor copy of the current parameters.

    Input:  model on DEVICE.
    Output: Params with the same keys/shapes as model.named_parameters(), on DEVICE.

    Real spec: {n: p.detach().clone()}; values equal the current parameters and are independent copies
    (changing the model afterwards does not change the snapshot).
    """
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def ewc_loss(model: nn.Module, fishers: list[Params], anchors: list[Params], lam: float) -> torch.Tensor:
    """Quadratic penalty over all previous tasks (penalty only, no task loss).

    Input:  model on DEVICE; fishers[k], anchors[k] = Params of previous task k (same length); lam >= 0.
    Output: float32 tensor of shape () on DEVICE.

    Real spec: (lam/2) * sum_k sum_n sum_i F_k[n]_i * (theta_n,i - A_k[n]_i)**2;
    exactly 0. for empty lists; gradient flows to the model parameters.
    """
    penalty = torch.zeros((), device=DEVICE)
    for fisher, anchor in zip(fishers, anchors, strict=True):
        for n, p in model.named_parameters():
            penalty = penalty + (fisher[n] * (p - anchor[n]) ** 2).sum()
    return lam / 2 * penalty


def train_sequential(model: nn.Module, tasks: list[TaskLoaders], task_classes: list[list[int]],
                     method: Literal["sgd", "l2", "ewc"], lam: float, epochs: int, lr: float = 1e-3) -> AccMatrix:
    """Train on the tasks one after another and record the accuracy matrix.

    Input:  model on DEVICE; tasks = list of T (train_loader, test_loader); task_classes = list of T label lists;
            method "sgd" | "l2" | "ewc"; lam (ignored for "sgd"); epochs per task; lr.
    Output: AccMatrix T x T, floats in [0,1], acc[t][j] = accuracy on task j after training task t (no None).
    Raises: ValueError if method is not one of "sgd", "l2", "ewc", or if len(tasks) != len(task_classes).
            FloatingPointError if a training loss is NaN or inf (training diverged, e.g. lr * lam too large);
            raised before the optimizer step, so a diverged run never returns an accuracy matrix silently.

    Real spec: per task k a fresh torch.optim.SGD(lr);
    loss = CrossEntropy(mask_logits(model(x), task_classes[k]), y) + ewc_loss(model, fishers, anchors, lam)
    (no penalty for "sgd"); after each task append (ones_fisher | compute_fisher, snapshot) for "l2" / "ewc",
    then evaluate on ALL T tasks: evaluate(model, [te for _, te in tasks], task_classes).
    """
    if method not in ("sgd", "l2", "ewc"):
        raise ValueError(f"unknown method {method!r}")
    if len(tasks) != len(task_classes):
        raise ValueError(f"tasks and task_classes length mismatch: {len(tasks)} != {len(task_classes)}")
    fishers: list[Params] = []
    anchors: list[Params] = []
    acc: AccMatrix = []
    for (train_loader, _), classes in zip(tasks, task_classes):
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        model.train()
        for _ in range(epochs):
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = nn.functional.cross_entropy(mask_logits(model(x), classes), y)
                if method != "sgd":
                    loss = loss + ewc_loss(model, fishers, anchors, lam)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite loss ({loss.item()}) on task {len(acc)}: method={method!r}, lam={lam:g}, "
                        f"lr={lr:g}; training diverged, try a smaller lam or lr")
                opt.zero_grad()
                loss.backward()
                opt.step()
        if method != "sgd":
            fishers.append(ones_fisher(model) if method == "l2" else compute_fisher(model, train_loader, classes))
            anchors.append(snapshot(model))
        acc.append(evaluate(model, [te for _, te in tasks], task_classes))
    return acc
