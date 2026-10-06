"""Evaluation, result storage and plotting (owner: Bình).

Conventions: batches on CPU (x float32 (B,1,28,28) in [0,1], y int64 (B,)); model on DEVICE.
AccMatrix: T x T floats in [0,1]; acc[t][j] = accuracy on task j after training task t (j>t also measured).
"""
import os
from typing import Any

from torch import nn
from torch.utils.data import DataLoader

from common import RESULTS_DIR, AccMatrix

_STORE: list[dict] = []  # module-level, used only by the stubs


def evaluate(model: nn.Module, test_loaders: list[DataLoader], task_classes: list[list[int]]) -> list[float]:
    """Accuracy of the model on every task.

    Input:  model on DEVICE; test_loaders = list of T DataLoaders (NOT pairs; callers pass [te for _, te in tasks]);
            task_classes = list of T label lists.
    Output: list[float] of length T, values in [0,1].

    Real spec: model.eval() + torch.no_grad(); per task j: preds = mask_logits(model(x), task_classes[j]).argmax(1),
    accuracy vs y; restore the previous train/eval mode afterwards.

    STUB: returns [0.1]*len(test_loaders).
    """
    # TODO(Bình): real implementation
    return [0.1] * len(test_loaders)


def save_result(kind: str, method: str, lam: float, seed: int, acc: AccMatrix, params: dict[str, Any],
                out_dir: str = RESULTS_DIR) -> str:
    """Persist one run.

    Input:  kind, method, lam, seed identify the run; acc = T x T AccMatrix; params must contain "lr" and "epochs".
    Output: path string f"{out_dir}/{kind}_{method}_lam{lam:g}_seed{seed}.json".

    Real spec: os.makedirs(out_dir, exist_ok=True) and write that JSON file with the 7 fields
    kind, method, lam, seed, lr, epochs, acc.

    STUB: appends the record to _STORE, writes NOTHING to disk, returns the path.
    """
    # TODO(Bình): real implementation
    path = f"{out_dir}/{kind}_{method}_lam{lam:g}_seed{seed}.json"
    _STORE.append({"kind": kind, "method": method, "lam": lam, "seed": seed,
                   "lr": params.get("lr"), "epochs": params.get("epochs"), "acc": acc})
    return path


def load_results(out_dir: str = RESULTS_DIR) -> list[dict[str, Any]]:
    """Load every saved run.

    Input:  out_dir containing the JSON files written by save_result.
    Output: list of dicts with fields kind, method, lam, seed, lr, epochs, acc.

    Real spec: json.load every *.json in out_dir.

    STUB: returns list(_STORE).
    """
    # TODO(Bình): real implementation
    return list(_STORE)


def plot_final_accuracy(results: list[dict[str, Any]], kind: str, out_path: str) -> None:
    """Final-accuracy comparison plot.

    Input:  results from load_results; kind "split" | "permuted" selects which runs to plot; out_path image file.
    Output: None; the image is written to out_path.

    Real spec: matplotlib plot of acc[-1] per task, the three methods (sgd, l2, ewc) compared,
    mean +/- std over seeds; save to out_path.

    STUB: creates the parent directory and touches out_path.
    """
    # TODO(Bình): real implementation
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "a").close()
