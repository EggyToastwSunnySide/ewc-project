#!/usr/bin/env python3
"""Main Permuted-MNIST experiment for one method: sgd, l2 or ewc.

Shared config (issue #6): Permuted-MNIST, 10 tasks, SGD lr=0.1, 10 epochs per task, batch 128;
lambda chosen on validation with 1 seed, final run on test with 3 seeds (0, 1, 2).

Usage (from anywhere; uses the Python you run it with, so use the one with CUDA torch):
    python run_experiment.py ewc --dry-run     # about a minute: 2 tasks, 1 epoch, writes nothing
    python run_experiment.py ewc               # sweep on validation, then final 3 seeds on test
    python run_experiment.py l2
    python run_experiment.py sgd               # no lambda: final 3 seeds only

Stages (--stage sweep | final | all, default all)
  sweep  holdout="val", seed --sweep-seed (default 0), lambdas in ascending order (--lams to override).
         Stops at the first lambda that diverges (FloatingPointError): larger ones would diverge too.
         -> results/val/permuted_<method>_lam<lam>_seed<seed>.json
  final  holdout="test", seeds --seeds (default 0 1 2), lambda = --lam if given, else the lambda with the
         best validation avg_acc (ties -> smaller lambda).
         -> results/permuted_<method>_lam<lam>_seed<seed>.json
A run whose JSON already exists (with the same lr / epochs / n_tasks) is skipped, and a lambda already
logged as diverged is not run again, so the script can be stopped with Ctrl+C and started again.
Every run, diverged ones included, is logged in results/logs/<method>.json and <method>.txt.
load_results only reads *.json directly inside the folder it is given, so results/logs and results/val
never mix into the test results.

Send results/ and results/val/ to Binh when the final stage is done.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
os.chdir(REPO)                 # common.ROOT is "." outside Kaggle -> data/ and results/ of this repo
sys.path.insert(0, str(REPO))  # flat layout; insert(0) so a same-named PyPI package never wins

KIND = "permuted"
DEFAULTS = {"n_tasks": 10, "lr": 0.1, "epochs": 10, "batch_size": 128}
DEFAULT_LAMS = {"ewc": [0.3, 1, 3, 10, 30, 100, 300], "l2": [1e-4, 1e-3, 1e-2, 1e-1, 1.0], "sgd": []}

try:
    sys.stdout.reconfigure(errors="replace")
except AttributeError:
    pass

_log_lines: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    _log_lines.append(msg)


def mean_std(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd


class Runner:
    def __init__(self, args, results_dir: str):
        import torch
        import ewc
        from common import DEVICE, make_model
        from data import get_tasks
        from eval import save_result
        from metrics import avg_acc, forgetting
        self.torch, self.ewc, self.DEVICE, self.make_model = torch, ewc, DEVICE, make_model
        self.get_tasks, self.save_result, self.avg_acc, self.forgetting = get_tasks, save_result, avg_acc, forgetting
        self.args = args
        self.results_dir = results_dir
        self.val_dir = os.path.join(results_dir, "val")
        self.log_dir = os.path.join(results_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_json = os.path.join(self.log_dir, f"{args.method}.json")
        self.log = json.load(open(self.log_json, encoding="utf-8")) if os.path.exists(self.log_json) else []

    # ------------------------------------------------------------------ helpers
    def _same_config(self, e: dict) -> bool:
        a = self.args
        return (e.get("lr") == a.lr and e.get("epochs") == a.epochs and e.get("n_tasks") == a.n_tasks)

    def _save_log(self) -> None:
        tmp = self.log_json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=1)
        os.replace(tmp, self.log_json)

    def summarize(self, rec: dict) -> dict:
        f = self.forgetting(rec["acc"])
        return {"avg_acc": self.avg_acc(rec["acc"]), "mean_forgetting": sum(f) / len(f) if f else 0.0}

    # ------------------------------------------------------------------ one run
    def run_one(self, lam: float, seed: int, holdout: str) -> dict:
        a, method = self.args, self.args.method
        out_dir = self.val_dir if holdout == "val" else self.results_dir
        path = os.path.join(out_dir, f"{KIND}_{method}_lam{lam:g}_seed{seed}.json")
        tag = f"{method} {holdout} lam={lam:g} seed={seed}"
        base = {"method": method, "lam": lam, "seed": seed, "holdout": holdout,
                "lr": a.lr, "epochs": a.epochs, "n_tasks": a.n_tasks}

        if os.path.exists(path):
            rec = json.load(open(path, encoding="utf-8"))
            if not (rec.get("lr") == a.lr and rec.get("epochs") == a.epochs and len(rec["acc"]) == a.n_tasks):
                raise SystemExit(f"{path} exists but was made with lr={rec.get('lr')}, epochs={rec.get('epochs')}, "
                                 f"{len(rec['acc'])} tasks. Move it away or use the same config.")
            say(f"  skip {tag}: already done ({os.path.relpath(path)})")
            return {**base, "status": "ok", **self.summarize(rec), "max_sumF_used": rec.get("max_sumF_used"),
                    "runtime_s": rec.get("runtime_s"), "path": path}
        for e in self.log:
            if (e["status"] == "diverged" and e["lam"] == lam and e["seed"] == seed and e["holdout"] == holdout
                    and e["method"] == method and self._same_config(e)):
                say(f"  skip {tag}: diverged in an earlier run")
                return e

        say(f"  run  {tag}")
        tasks, classes = self.get_tasks(KIND, a.n_tasks, batch_size=a.batch_size, seed=seed, holdout=holdout)
        self.torch.manual_seed(seed)   # DataLoader shuffling; make_model seeds the init itself
        model = self.make_model(seed)

        ewc_mod, t0 = self.ewc, time.time()
        real_fisher, real_eval = ewc_mod.compute_fisher, ewc_mod.evaluate
        sum_f, max_sum_f, rows = None, [], []

        def fisher_tracking(*fa, **fk):
            nonlocal sum_f
            F = real_fisher(*fa, **fk)
            sum_f = ({n: v.detach().clone() for n, v in F.items()} if sum_f is None
                     else {n: sum_f[n] + v.detach() for n, v in F.items()})
            max_sum_f.append(max(float(v.max()) for v in sum_f.values()))
            return F

        def eval_progress(*ea, **ek):
            row = real_eval(*ea, **ek)
            rows.append(row)
            t = len(rows)
            seen = row[:t]
            say(f"       task {t}/{a.n_tasks} done  {time.time() - t0:6.0f}s  mean acc on seen tasks "
                f"{sum(seen) / len(seen):.3f}")
            return row

        ewc_mod.compute_fisher, ewc_mod.evaluate = fisher_tracking, eval_progress
        try:
            acc = ewc_mod.train_sequential(model, tasks, classes, method, lam=lam, epochs=a.epochs, lr=a.lr)
            status, err = "ok", None
        except FloatingPointError as e:
            acc, status, err = None, "diverged", str(e)
        finally:
            ewc_mod.compute_fisher, ewc_mod.evaluate = real_fisher, real_eval
        runtime = round(time.time() - t0, 1)
        # the penalty while training task k uses F_0 + ... + F_{k-1}; the largest sum used is at the last task
        used = max_sum_f[a.n_tasks - 2] if len(max_sum_f) >= a.n_tasks - 1 and a.n_tasks >= 2 else \
            (max_sum_f[-1] if max_sum_f else None)

        entry = {**base, "status": status, "runtime_s": runtime, "max_sumF_used": used,
                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if status == "ok":
            params = {"lr": a.lr, "epochs": a.epochs, "batch_size": a.batch_size, "n_tasks": a.n_tasks,
                      "holdout": holdout, "runtime_s": runtime}
            if method == "ewc":
                params["max_sumF_used"] = used
            entry["path"] = self.save_result(KIND, method, lam, seed, acc, params, out_dir=out_dir)
            entry.update(self.summarize({"acc": acc}))
            say(f"       done in {runtime:.0f}s  avg_acc={entry['avg_acc']:.4f}  "
                f"mean_forgetting={entry['mean_forgetting']:.4f}"
                + (f"  max sumF used={used:.3g}" if used is not None else ""))
        else:
            entry["error"] = err
            entry["diverged_at_task"] = len(rows)
            say(f"       DIVERGED after {len(rows)} finished tasks ({runtime:.0f}s): {err}")
        self.log.append(entry)
        self._save_log()
        return entry

    # ------------------------------------------------------------------ stages
    def sweep(self, lams: list[float]) -> list[dict]:
        a = self.args
        say(f"\n== sweep on validation: {a.method}, seed {a.sweep_seed}, lambdas {[f'{x:g}' for x in lams]}")
        if a.method == "l2" and a.n_tasks >= 2:
            say(f"   stability estimate for l2: lam < 2/(lr*(T-1)) = {2 / (a.lr * (a.n_tasks - 1)):.3g}")
        out = []
        for lam in sorted(lams):
            r = self.run_one(lam, a.sweep_seed, "val")
            out.append(r)
            if a.method == "ewc" and r["status"] == "ok" and r.get("max_sumF_used"):
                say(f"       stability estimate for ewc from this run: lam < 2/(lr*max sumF) = "
                    f"{2 / (a.lr * r['max_sumF_used']):.3g}")
            if r["status"] == "diverged":
                say("   stop sweep: larger lambdas would diverge too")
                break
        return out

    def best_lambda(self, sweep_rows: list[dict]) -> float:
        ok = [r for r in sweep_rows if r["status"] == "ok"]
        if not ok:
            raise SystemExit("no lambda finished on validation; try smaller lambdas with --lams")
        best = max(ok, key=lambda r: (r["avg_acc"], -r["lam"]))
        return best["lam"]

    def final(self, lam: float) -> list[dict]:
        a = self.args
        say(f"\n== final on test: {a.method}, lam={lam:g}, seeds {a.seeds}")
        return [self.run_one(lam, s, "test") for s in a.seeds]


def report(method: str, sweep_rows: list[dict], final_rows: list[dict], lam: float | None) -> None:
    say("\n== summary")
    if sweep_rows:
        say("  validation sweep (seed %d):" % sweep_rows[0]["seed"])
        say("    lam        status    avg_acc  mean_forgetting  max_sumF_used  runtime_s")
        for r in sweep_rows:
            if r["status"] == "ok":
                msf = f"{r['max_sumF_used']:.3g}" if r.get("max_sumF_used") is not None else "-"
                say(f"    {r['lam']:<10g} ok        {r['avg_acc']:.4f}   {r['mean_forgetting']:.4f}"
                    f"           {msf:<13} {'-' if r.get('runtime_s') is None else r['runtime_s']}")
            else:
                say(f"    {r['lam']:<10g} diverged  -        -                -              {r.get('runtime_s')}")
    if lam is not None:
        say(f"  chosen lambda: {lam:g}")
    ok = [r for r in final_rows if r["status"] == "ok"]
    if ok:
        m, sd = mean_std([r["avg_acc"] for r in ok])
        fm, fsd = mean_std([r["mean_forgetting"] for r in ok])
        say(f"  test, {len(ok)} seed(s): avg_acc {m:.4f} +- {sd:.4f}   mean_forgetting {fm:.4f} +- {fsd:.4f}")
    bad = [r for r in final_rows if r["status"] != "ok"]
    if bad:
        say(f"  WARNING: {len(bad)} final run(s) diverged: seeds {[r['seed'] for r in bad]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["sgd", "l2", "ewc"])
    ap.add_argument("--stage", choices=["sweep", "final", "all"], default="all")
    ap.add_argument("--lams", type=float, nargs="+", help="lambdas for the sweep (default depends on method)")
    ap.add_argument("--lam", type=float, help="lambda for the final stage; skips choosing it from the sweep")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sweep-seed", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=DEFAULTS["n_tasks"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--dry-run", action="store_true",
                    help="2 tasks, 1 epoch, first 2 lambdas, seed 0, into a temporary folder that is deleted")
    args = ap.parse_args()

    lams = args.lams if args.lams else DEFAULT_LAMS[args.method]
    if args.dry_run:
        args.n_tasks, args.epochs, args.seeds = 2, 1, [0]
        lams = lams[:2]
    if args.method == "sgd":
        lams = []

    tmp = tempfile.TemporaryDirectory() if args.dry_run else None
    from common import RESULTS_DIR
    results_dir = tmp.name if tmp else RESULTS_DIR
    log_txt = None
    try:
        r = Runner(args, results_dir)
        log_txt = os.path.join(r.log_dir, f"{args.method}.txt")
        say(f"repo: {REPO}")
        say(f"device: {r.DEVICE}   torch {r.torch.__version__}"
            + ("" if r.DEVICE == "cuda" else "   (no CUDA: this will be slow)"))
        say(f"config: {KIND}, {args.n_tasks} tasks, lr={args.lr:g}, epochs={args.epochs}, "
            f"batch={args.batch_size}" + ("   [DRY RUN, temporary folder]" if args.dry_run else ""))

        sweep_rows, final_rows, lam = [], [], None
        if args.stage in ("sweep", "all") and lams:
            sweep_rows = r.sweep(lams)
        if args.stage in ("final", "all"):
            if args.method == "sgd":
                lam = 0.0
            elif args.lam is not None:
                lam = args.lam
            else:
                if not sweep_rows:  # --stage final: read the sweep from earlier runs
                    sweep_rows = [r.run_one(x, args.sweep_seed, "val") for x in sorted(lams)
                                  if os.path.exists(os.path.join(r.val_dir, f"{KIND}_{args.method}_lam{x:g}"
                                                                            f"_seed{args.sweep_seed}.json"))]
                lam = r.best_lambda(sweep_rows)
            final_rows = r.final(lam)
        report(args.method, sweep_rows, final_rows, lam)
        if not args.dry_run:
            say(f"\nresults: {os.path.relpath(r.results_dir)}  validation: {os.path.relpath(r.val_dir)}  "
                f"log: {os.path.relpath(r.log_dir)}")
        else:
            say("\ndry run OK: nothing was written to the repo.")
        return 0
    except KeyboardInterrupt:
        say("\nstopped. Finished runs are saved; run the same command again to continue.")
        return 130
    finally:
        if log_txt and not args.dry_run:
            with open(log_txt, "a", encoding="utf-8") as f:
                f.write("\n".join(_log_lines) + "\n\n")
        if tmp:
            tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
