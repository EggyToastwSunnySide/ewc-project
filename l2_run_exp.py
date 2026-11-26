"""L2 lambda sweep (Task 2, Phase 3). Run from the repo root:

    # 1) sweep lambda on validation, 1 seed  -> results/val/
    python l2_run_exp.py --holdout val --epochs E --lr 1e-2 --lams 0.001 0.01 0.1 1 10 --seeds 0
    # 2) final run with the chosen lambda, 3 seeds on test -> results/
    python l2_run_exp.py --holdout test --epochs E --lr 1e-2 --lams <best>

Already-saved runs with the same lr/epochs/holdout are skipped, so it can be re-run after an interruption.
"""
import argparse
import json
import os
import sys
import time

from common import DEVICE, RESULTS_DIR, make_model
from data import get_tasks
from eval import save_result
from ewc import train_sequential

ap = argparse.ArgumentParser()
ap.add_argument("--holdout", required=True, choices=["val", "test"])
ap.add_argument("--kind", default="permuted", choices=["permuted", "split"])
ap.add_argument("--n-tasks", type=int, default=10)
ap.add_argument("--epochs", type=int, required=True)  # must match the SGD / EWC runs
ap.add_argument("--lr", type=float, required=True)    # must match the SGD / EWC runs
ap.add_argument("--lams", type=float, nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = ap.parse_args()

# save_result's file name has no holdout, so validation runs go to their own folder
out_dir = os.path.join(RESULTS_DIR, "val") if args.holdout == "val" else RESULTS_DIR
cfg = {"lr": args.lr, "epochs": args.epochs, "holdout": args.holdout}

print(f"device={DEVICE} holdout={args.holdout} kind={args.kind} n_tasks={args.n_tasks} "
      f"epochs={args.epochs} lr={args.lr:g} -> {out_dir}")
for lam in args.lams:
    if args.lr * lam * (args.n_tasks - 1) >= 2:
        print(f"warning: lr*lam*(T-1) = {args.lr * lam * (args.n_tasks - 1):.2f} >= 2, lam={lam:g} will likely diverge")
    for seed in args.seeds:
        path = os.path.join(out_dir, f"{args.kind}_l2_lam{lam:g}_seed{seed}.json")
        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
            old_cfg = {k: old.get(k) for k in cfg}
            if old_cfg != cfg:
                sys.exit(f"{path} was run with {old_cfg}, now {cfg}. Move it elsewhere first.")
            print(f"lam={lam:g} seed={seed}: exists, skip")
            continue
        tasks, classes = get_tasks(args.kind, args.n_tasks, seed=seed, holdout=args.holdout)
        model = make_model(seed)
        t0 = time.time()
        try:
            acc = train_sequential(model, tasks, classes, "l2", lam, args.epochs, args.lr)
        except FloatingPointError as e:
            print(f"lam={lam:g} seed={seed}: DIVERGED, skipping this lam ({e})")
            break
        dt = time.time() - t0
        save_result(args.kind, "l2", lam, seed, acc, {**cfg, "runtime_s": dt}, out_dir=out_dir)
        print(f"lam={lam:g} seed={seed}: avg_acc={sum(acc[-1]) / len(acc[-1]):.3f} ({dt:.0f}s)")