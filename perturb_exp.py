"""Thi nghiem nhieu trong so ("quen co chu dich"), ban v2. Chay tu thu muc goc:

  # 1) hieu chinh dai nhieu tren val
  python perturb_exp.py --holdout val --method ewc --lam 30 --epochs 10 --lr 0.1 --n-tasks 10 --seeds 0 --noise-seeds 2 --norms 0 5 10 20 30 50 70 100
  # 2) chay that tren test (moi seed mot process, khoang 17 phut/seed tren RTX 5070 Ti); gop bang analyze_test.py
  python perturb_exp.py --holdout test --method ewc --lam 30 --epochs 10 --lr 0.1 --n-tasks 10 --seeds 0 --noise-seeds 3 --norms 0 5 10 20 30 50 70 100

Changes from v1 (commit c5f4ed3):
  - modes restricted to F>0 weights: uniform_pos, inv_fisher_pos; diagnostic zero_only (noise only on F==0)
  - norm 0 always included
  - paired differences (inv_fisher_pos - uniform_pos, inv_fisher - uniform) with std ddof=1 over (seed x noise seed)
  - unique output tag (method, lam, holdout, epochs, lr, n-tasks, seeds, noise-seeds, hash of norms)
  - restore in try/finally from theta0.clone(), so model parameters never alias theta0
  - per old task and per layer: fraction of F == 0 (weights and biases separately), printed and saved
  - code in main(), so make_scale / acc_under_noise / paired_stats can be imported by tests
  - empty subset for a mode raises ValueError instead of dividing by zero
Decision rules (fixed before the test run): decision_rules.md. Results: PERTURB_RESULTS.md.
"""
import argparse, hashlib, json, os
import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from common import RESULTS_DIR, make_model
from data import get_tasks
from eval import evaluate
from ewc import train_sequential
from fisher import compute_fisher

ALL_MODES = ["uniform", "inv_fisher", "fisher", "uniform_pos", "inv_fisher_pos", "zero_only"]
PAIRS = [("inv_fisher_pos", "uniform_pos"), ("inv_fisher", "uniform")]


def make_scale(flat_F, mode):
    N = flat_F.numel()
    if mode == "uniform":    return torch.ones(N)
    F = flat_F.detach().cpu()
    pos = F > 0
    if mode == "uniform_pos": return pos.float()
    if mode == "zero_only":   return (~pos).float()
    if mode == "inv_fisher_pos":
        s = torch.zeros(N)
        n = int(pos.sum())
        if n:
            r = torch.tensor(rankdata(F[pos].numpy(), method="average") / n, dtype=torch.float32)
            s[pos] = 1.0 - r + 1.0 / n                       # same inversion as inv_fisher, ranks among F>0 only
        return s
    r = torch.tensor(rankdata(F.numpy(), method="average") / N, dtype=torch.float32)
    if mode == "fisher":     return r
    if mode == "inv_fisher": return 1.0 - r + 1.0 / N
    raise ValueError(mode)


@torch.no_grad()
def acc_under_noise(model, theta0, scale, norm, seed, test_loader, classes):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(theta0.numel(), generator=g) * scale  # same z for every mode / norm / task
    if norm > 0:
        nn_ = noise.norm()
        if nn_ == 0:
            raise ValueError("scale is zero everywhere: the selected weight subset is empty")
        noise *= norm / nn_                                    # same L2 norm for every mode
    else:
        noise.zero_()
    vector_to_parameters(theta0 + noise.to(theta0.device), model.parameters())
    try:
        return evaluate(model, [test_loader], [classes])[0]
    finally:
        vector_to_parameters(theta0.clone(), model.parameters())   # clone: parameters must not alias theta0


def zero_fractions(F):
    return {n: float((f == 0).float().mean()) for n, f in F.items()}


def norms_tag(norms):
    return hashlib.sha1(json.dumps(norms).encode()).hexdigest()[:8]


def paired_stats(runs, modes, norms, pairs=PAIRS):
    """runs: (mode, norm, seed, ns) -> list of acc per old task. Returns {"a-b": {norm: (mean, std ddof=1, n)}}."""
    out = {}
    for a, b in pairs:
        if a not in modes or b not in modes:
            continue
        d = {}
        for norm in norms:
            keys = sorted((s, ns) for (m, n, s, ns) in runs if m == a and n == norm)
            diff = [np.mean(runs[(a, norm, s, ns)]) - np.mean(runs[(b, norm, s, ns)]) for s, ns in keys]
            d[norm] = (float(np.mean(diff)), float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan"), len(diff))
        out[f"{a}-{b}"] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True, choices=["val", "test"])
    ap.add_argument("--method", default="ewc", choices=["sgd", "l2", "ewc"])
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--kind", default="permuted")
    ap.add_argument("--n-tasks", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--noise-seeds", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    ap.add_argument("--norms", type=float, nargs="+", required=True)
    args = ap.parse_args()
    norms = sorted(set([0.0] + args.norms))                    # norm 0 always included

    runs, base, zero_frac = {}, [], {}
    for seed in args.seeds:
        tasks, classes = get_tasks(args.kind, args.n_tasks, seed=seed, holdout=args.holdout)
        model = make_model(seed)
        train_sequential(model, tasks, classes, args.method, args.lam, args.epochs, args.lr)
        theta0 = parameters_to_vector(model.parameters()).detach().clone()
        old = range(args.n_tasks - 1)
        base.append(float(np.mean([evaluate(model, [tasks[j][1]], [classes[j]])[0] for j in old])))
        print(f"seed={seed}: acc task cu truoc nhieu = {base[-1]:.4f}")
        for j in old:
            F = compute_fisher(model, tasks[j][0], classes[j])
            zero_frac.setdefault(str(seed), {})[str(j)] = zf = zero_fractions(F)
            print(f"  task {j} F==0: " + " ".join(f"{n}={v:.1%}" for n, v in zf.items()))
            flat_F = torch.cat([F[n].flatten() for n, _ in model.named_parameters()])
            for mode in args.modes:
                scale = make_scale(flat_F, mode)
                for norm in norms:
                    for ns in range(args.noise_seeds):
                        a = acc_under_noise(model, theta0, scale, norm, 1000 * seed + ns, tasks[j][1], classes[j])
                        runs.setdefault((mode, norm, seed, ns), []).append(a)
        assert torch.equal(parameters_to_vector(model.parameters()), theta0)

    summary = {m: {} for m in args.modes}   # per mode: mean, std (ddof=0, as in the original) over seed x noise seed
    print(f"\n{'mode':15s} {'norm':>6s} {'acc mean':>9s} {'std':>7s}")
    for mode in args.modes:
        for norm in norms:
            vals = [np.mean(v) for (m, n, _, _), v in runs.items() if m == mode and n == norm]
            summary[mode][norm] = (float(np.mean(vals)), float(np.std(vals)))
            print(f"{mode:15s} {norm:6g} {summary[mode][norm][0]:9.4f} {summary[mode][norm][1]:7.4f}")
    paired = paired_stats(runs, args.modes, norms)
    for name, d in paired.items():
        print(f"\npaired {name} (std ddof=1)")
        for norm, (mu, sd, n) in d.items():
            print(f"  norm {norm:6g}: {mu:+.4f} +- {sd:.4f}  (n={n})")

    out_dir = os.path.join(RESULTS_DIR, "perturb"); os.makedirs(out_dir, exist_ok=True)
    tag = (f"{args.kind}_{args.method}_lam{args.lam:g}_{args.holdout}_e{args.epochs}_lr{args.lr:g}_t{args.n_tasks}"
           f"_s{'-'.join(map(str, args.seeds))}_ns{args.noise_seeds}_n{norms_tag(norms)}")
    with open(os.path.join(out_dir, tag + ".json"), "w") as fh:
        json.dump({"args": vars(args), "norms": norms, "base": base, "zero_frac": zero_frac,
                   "summary": {m: {str(k): v for k, v in d.items()} for m, d in summary.items()},
                   "paired": {p: {str(k): v for k, v in d.items()} for p, d in paired.items()},
                   "runs": [[m, n, s, ns, v] for (m, n, s, ns), v in runs.items()]}, fh, indent=1)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for mode in args.modes:
        mu = np.array([summary[mode][n][0] for n in norms]); sd = np.array([summary[mode][n][1] for n in norms])
        ax.plot(norms, mu, marker="o", label=mode); ax.fill_between(norms, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("noise norm (L2)"); ax.set_ylabel("accuracy, task cu (mean)"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, tag + ".png"), dpi=200)
    print("saved to", os.path.join(out_dir, tag))


if __name__ == "__main__":
    main()
