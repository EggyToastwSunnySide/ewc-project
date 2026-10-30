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
    """
    if n_samples <= 0: raise ValueError(f"n_samples must be positive, got {n_samples}")
    device = next(model.parameters()).device #common device
    trained_model = model.training
    model.eval()
    try:
        step = 0
        F = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        with torch.enable_grad():
            for x,_ in loader:
                for img in x:
                    if step >= n_samples: break
                    x_n = img.unsqueeze(0).to(device)
                    logits = mask_logits(model(x_n), classes)
                    prob = torch.softmax(logits, dim=1)
                    y = torch.multinomial(prob, 1).item()
                    loss = -torch.log_softmax(logits, dim=1)[0, y]
                    model.zero_grad()
                    loss.backward()
                    for n, param in model.named_parameters():
                        F[n] += param.grad.detach() ** 2
                    step+=1
                if step>=n_samples: break
            if step == 0: raise ValueError("loader yielded no images")
            F = {n: F_i /step for n, F_i in F.items()}
    finally:
        model.zero_grad(set_to_none=True)
        model.train(trained_model)
    return F

def ones_fisher(model: nn.Module) -> Params:
    """Constant Fisher for the L2 baseline.

    Input:  model on DEVICE.
    Output: Params with the same keys/shapes as model.named_parameters(), float32, on DEVICE.
    Real spec: {n: torch.ones_like(p).detach()} (every entry equals 1).
    """
    return {n: torch.ones_like(p).detach() for n, p in model.named_parameters()} #F_i = 1
