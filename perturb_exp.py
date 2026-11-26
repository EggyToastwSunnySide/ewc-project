"""Thi nghiem nhieu trong so ("quen co chu dich"). Chay tu thu muc goc:

  # 1) hieu chinh dai nhieu tren val (chi mode uniform, 1 seed)
  python perturb_exp.py --holdout val --method ewc --lam 30 --epochs E --lr LR --seeds 0 --noise-seeds 1 --modes uniform --norms 1 2 5 10 20 50 100
  # 2) chay that tren test voi dai nhieu da chon
  python perturb_exp.py --holdout test --method ewc --lam 30 --epochs E --lr LR --norms <dai da chon>
"""
import argparse, json, os
import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from common import RESULTS_DIR, make_model
from data import get_tasks
from eval import evaluate
from ewc import train_sequential
from fisher import compute_fisher

ap = argparse.ArgumentParser()
ap.add_argument("--holdout", required=True, choices=["val", "test"])
ap.add_argument("--method", default="ewc", choices=["sgd", "l2", "ewc"])
ap.add_argument("--lam", type=float, default=30.0)
ap.add_argument("--epochs", type=int, required=True)   # phai khop voi cac lan chay chinh
ap.add_argument("--lr", type=float, required=True)     # phai khop voi cac lan chay chinh
ap.add_argument("--kind", default="permuted")
ap.add_argument("--n-tasks", type=int, default=10)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])   # seed cua mo hinh
ap.add_argument("--noise-seeds", type=int, default=3)                # so lan boc nhieu / mo hinh
ap.add_argument("--modes", nargs="+", default=["uniform", "inv_fisher", "fisher"])
ap.add_argument("--norms", type=float, nargs="+", required=True)
args = ap.parse_args()


def make_scale(flat_F, mode):
    r = torch.tensor(rankdata(flat_F.cpu().numpy(), method="average") / flat_F.numel(), dtype=torch.float32)
    if mode == "uniform":    return torch.ones_like(r)
    if mode == "fisher":     return r                          # nhieu chu yeu o trong so quan trong
    if mode == "inv_fisher": return 1.0 - r + 1.0 / r.numel()  # nhieu chu yeu o trong so it quan trong
    raise ValueError(mode)


@torch.no_grad()
def acc_under_noise(model, theta0, scale, norm, seed, test_loader, classes):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(theta0.numel(), generator=g) * scale
    noise *= norm / noise.norm()                               # cung chuan L2 giua cac mode
    vector_to_parameters(theta0 + noise.to(theta0.device), model.parameters())
    a = evaluate(model, [test_loader], [classes])[0]
    vector_to_parameters(theta0, model.parameters())           # khoi phuc
    return a


runs = {}   # (mode, norm, seed, noise_seed) -> list acc theo tung task cu
base = []
for seed in args.seeds:
    tasks, classes = get_tasks(args.kind, args.n_tasks, seed=seed, holdout=args.holdout)
    model = make_model(seed)
    train_sequential(model, tasks, classes, args.method, args.lam, args.epochs, args.lr)
    theta0 = parameters_to_vector(model.parameters()).detach().clone()
    old = range(args.n_tasks - 1)                              # cac task cu: 0..T-2
    base.append(float(np.mean([evaluate(model, [tasks[j][1]], [classes[j]])[0] for j in old])))
    print(f"seed={seed}: acc task cu truoc nhieu = {base[-1]:.3f}")
    for j in old:
        F = compute_fisher(model, tasks[j][0], classes[j])     # Fisher cua task j tren trong so cuoi
        flat_F = torch.cat([F[n].flatten() for n, _ in model.named_parameters()])
        for mode in args.modes:
            scale = make_scale(flat_F, mode)
            for norm in args.norms:
                for ns in range(args.noise_seeds):
                    a = acc_under_noise(model, theta0, scale, norm, 1000 * seed + ns, tasks[j][1], classes[j])
                    runs.setdefault((mode, norm, seed, ns), []).append(a)

# gop: trung binh qua task cu, roi mean/std qua (seed mo hinh x seed nhieu)
summary = {m: {} for m in args.modes}
print(f"\n{'mode':12s} {'norm':>8s} {'acc mean':>10s} {'std':>8s}")
for mode in args.modes:
    for norm in args.norms:
        vals = [np.mean(v) for (m, n, _, _), v in runs.items() if m == mode and n == norm]
        summary[mode][norm] = (float(np.mean(vals)), float(np.std(vals)))
        print(f"{mode:12s} {norm:8g} {summary[mode][norm][0]:10.3f} {summary[mode][norm][1]:8.3f}")

out_dir = os.path.join(RESULTS_DIR, "perturb"); os.makedirs(out_dir, exist_ok=True)
tag = f"{args.kind}_{args.method}_lam{args.lam:g}_{args.holdout}"
with open(os.path.join(out_dir, tag + ".json"), "w") as fh:
    json.dump({"args": vars(args), "base": base, "summary": {m: {str(k): v for k, v in d.items()} for m, d in summary.items()}}, fh, indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
for mode in args.modes:
    mu = np.array([summary[mode][n][0] for n in args.norms]); sd = np.array([summary[mode][n][1] for n in args.norms])
    ax.plot(args.norms, mu, marker="o", label=mode); ax.fill_between(args.norms, mu - sd, mu + sd, alpha=0.2)
ax.set_xlabel("noise norm (L2)"); ax.set_ylabel("accuracy, task cu (mean)"); ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(out_dir, tag + ".png"), dpi=200)
print("saved to", out_dir)