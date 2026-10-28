"""Evaluation, result storage and plotting (owner: Bình).

Conventions: batches on CPU (x float32 (B,1,28,28) in [0,1], y int64 (B,)); model on DEVICE.
AccMatrix: T x T floats in [0,1]; acc[t][j] = accuracy on task j after training task t (j>t also measured).
Signatures follow the 07/10 function spec and the stubs they replace; do not change them.
"""
import csv
import glob
import json
import os
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import DEVICE, RESULTS_DIR, AccMatrix, mask_logits


# --------------------------------------------------------------------------- evaluate
def evaluate(model: nn.Module, test_loaders: list[DataLoader],
             task_classes: list[list[int]]) -> list[float]:
    """Accuracy in [0, 1] of `model` on each task's test set (logits masked to that task's classes)."""
    if len(test_loaders) != len(task_classes):
        raise ValueError(f"{len(test_loaders)} test loaders but {len(task_classes)} class lists")
    was_training = model.training
    model.eval()
    accs: list[float] = []
    try:
        with torch.no_grad():
            for loader, classes in zip(test_loaders, task_classes):
                correct, total = 0, 0
                for x, y in loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    pred = mask_logits(model(x), classes).argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.numel()
                accs.append(correct / total if total else 0.0)
    finally:
        model.train(was_training)
    return accs


# --------------------------------------------------------------------------- save / load
def _check_acc(acc: AccMatrix) -> None:
    T = len(acc)
    if T == 0 or any(len(r) != T for r in acc):
        raise ValueError("acc must be a non-empty T x T matrix")
    if any(not (0.0 <= float(v) <= 1.0) for r in acc for v in r):   # also rejects NaN
        raise ValueError("acc entries must be in [0, 1]")


def save_result(kind: str, method: str, lam: float, seed: int, acc: AccMatrix,
                params: dict[str, Any], out_dir: str = RESULTS_DIR) -> str:
    """Write results/{kind}_{method}_lam{lam:g}_seed{seed}.json and return its path.

    JSON: kind, method, lam, seed, lr, epochs, acc. Any further key in `params`
    (e.g. "runtime_s") is stored too, so the report can show runtimes.
    """
    _check_acc(acc)
    os.makedirs(out_dir, exist_ok=True)
    rec: dict[str, Any] = {"kind": kind, "method": method, "lam": float(lam), "seed": int(seed),
                           "lr": params.get("lr"), "epochs": params.get("epochs"),
                           "acc": [[float(v) for v in r] for r in acc]}
    for k, v in params.items():
        rec.setdefault(k, v)
    path = os.path.join(out_dir, f"{kind}_{method}_lam{lam:g}_seed{seed}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, path)
    return path


def load_results(out_dir: str = RESULTS_DIR) -> list[dict[str, Any]]:
    """Read every *.json in out_dir (sorted by file name); [] if the folder does not exist."""
    out = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        with open(p, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


# --------------------------------------------------------------------------- plot
_METHODS = [("sgd", "Standard (SGD)"), ("l2", "L2"), ("ewc", "EWC")]   # fixed order -> fixed colour
_COLORS = {"sgd": "#2a78d6", "l2": "#eb6834", "ewc": "#1baf7a"}
_INK, _INK2, _INK3, _GRID, _AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _final(r: dict) -> np.ndarray:
    return np.asarray(r["acc"], dtype=float)[-1]


def _avg(rs: list[dict]) -> float:
    return float(np.mean([_final(r).mean() for r in rs]))


def plot_final_accuracy(results: list[dict[str, Any]], kind: str, out_path: str,
                        lam: dict[str, float] | None = None) -> None:
    """acc[-1] per task, mean +- std over seeds, one colour per method; also writes <out_path stem>.csv.

    A method run with several lambdas is drawn at one lambda: `lam={"ewc": 1000.0}` if given
    (optional extra argument, callers need not pass it), otherwise the lambda with the best
    mean final accuracy. The lambda used is shown in the legend. Choose it on VALIDATION data
    for the final report, not by looking at test accuracy.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lam = lam or {}
    series = []   # (key, label, T, mean[T+1], std[T+1], n_seeds)
    for key, name in _METHODS:
        rs = [r for r in results if r.get("kind") == kind and r.get("method") == key]
        if not rs:
            continue
        lams = sorted({float(r["lam"]) for r in rs})
        pick = float(lam[key]) if key in lam else max(lams, key=lambda l: _avg([r for r in rs if float(r["lam"]) == l]))
        rs = [r for r in rs if float(r["lam"]) == pick]
        F = np.stack([_final(r) for r in rs]) * 100                    # seeds x T
        F = np.concatenate([F, F.mean(axis=1, keepdims=True)], axis=1)   # + "Average"
        sd = F.std(axis=0, ddof=1) if len(rs) > 1 else np.zeros(F.shape[1])
        label = name if key == "sgd" else f"{name} ($\\lambda$={pick:g})"
        series.append((key, label, F.shape[1] - 1, F.mean(axis=0), sd, len(rs)))
    if not series:
        raise ValueError(f"no results for kind={kind!r}")
    T = series[0][2]
    if any(s[2] != T for s in series):
        raise ValueError("methods have different numbers of tasks")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": _AXIS, "axes.labelcolor": _INK2,
                         "xtick.color": _INK3, "ytick.color": _INK3})
    fig, ax = plt.subplots(figsize=(7.0, 3.4), constrained_layout=True)
    xs = np.arange(T + 1, dtype=float)
    xs[T] += 0.5                                                       # gap before "Average"
    off = (np.arange(len(series)) - (len(series) - 1) / 2) * 0.22
    for (key, label, _, m, s, n), o in zip(series, off):
        ax.errorbar(xs + o, m, yerr=s, fmt="o", color=_COLORS[key], markersize=7, elinewidth=1.2,
                    capsize=2.5, markeredgecolor="white", markeredgewidth=1.2,
                    label=f"{label}, {n} seed{'s' if n > 1 else ''}")
    ax.axvline(T - 0.25, color=_AXIS, linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Task {j + 1}" for j in range(T)] + ["Average"])
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_title(f"Accuracy after the last task ({kind})", color=_INK)
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=len(series), frameon=False)
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    with open(os.path.splitext(out_path)[0] + ".csv", "w", newline="", encoding="utf-8") as f:   # table twin
        w = csv.writer(f)
        w.writerow(["method"] + [f"task{j + 1}" for j in range(T)] + ["average"])
        for key, label, _, m, s, n in series:
            w.writerow([key] + [f"{a:.2f} ± {b:.2f}" for a, b in zip(m, s)])
