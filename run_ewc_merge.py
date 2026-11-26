"""Exact quadratic consolidation; run from the root of ewc-project-main."""
import argparse
import json
import math
import os
from pathlib import Path
import time

# Must be set before the CUDA context is initialized for deterministic CUDA linear algebra.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn

from common import DEVICE, Params, make_model, mask_logits
from data import get_tasks
from eval import evaluate
from ewc import ewc_loss, snapshot, train_sequential
from fisher import compute_fisher
from metrics import avg_acc, forgetting


@torch.no_grad()
def merge_state(state: tuple[Params, Params] | None, fisher: Params,
                anchor: Params) -> tuple[Params, Params]:
    """Return (sum of diagonal Fishers, Fisher-weighted anchor), as detached tensors."""
    if fisher.keys() != anchor.keys() or (
        state is not None and (state[0].keys() != fisher.keys() or state[1].keys() != fisher.keys())
    ):
        raise ValueError("Fisher/anchor key mismatch")
    if state is None:
        return ({n: f.detach().clone() for n, f in fisher.items()},
                {n: a.detach().clone() for n, a in anchor.items()})
    old_fisher, old_anchor = state
    sums, means = {}, {}
    for n, new_f in fisher.items():
        total = old_fisher[n] + new_f
        zero = total == 0
        safe = torch.where(zero, 1, total)
        weighted = (old_fisher[n] / safe) * old_anchor[n] + (new_f / safe) * anchor[n]
        sums[n] = total
        means[n] = torch.where(zero, anchor[n], weighted)
    return sums, means


def merged_penalty(model, state, lam):
    if state is None:
        return next(model.parameters()).new_zeros(())
    fisher, anchor = state
    return (lam / 2) * sum(
        (fisher[n] * (p - anchor[n]).square()).sum() for n, p in model.named_parameters()
    )


def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def train_merged(model, tasks, task_classes, lam, epochs, lr, fisher_transform=None,
                 expected_first_row=None):
    """Match ewc.train_sequential(method='ewc'), changing only penalty storage/evaluation."""
    if len(tasks) != len(task_classes):
        raise ValueError("tasks and task_classes length mismatch")
    state = None
    acc, state_bytes = [], []
    for i, ((train_loader, _), classes) in enumerate(zip(tasks, task_classes), start=1):
        state_bytes.append(0 if state is None else sum(tensor_bytes(d.values()) for d in state))
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        model.train()
        for _ in range(epochs):
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = nn.functional.cross_entropy(mask_logits(model(x), classes), y)
                loss = loss + merged_penalty(model, state, lam)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite merged loss on task {i}, lambda={lam:g}, lr={lr:g}")
                opt.zero_grad()
                loss.backward()
                opt.step()
        # Match the original order and call Fisher even after the final task.
        fisher = compute_fisher(model, train_loader, classes)
        if fisher_transform is not None and i < len(tasks):
            fisher = fisher_transform(fisher)
        state = merge_state(state, fisher, snapshot(model))
        acc.append(evaluate(model, [te for _, te in tasks], task_classes))
        if i == 1 and expected_first_row is not None and acc[0] != expected_first_row:
            raise RuntimeError("Task 1 accuracy row differs before shuffled penalty could act; check baseline and environment")
        label = "shuffled" if fisher_transform is not None else "merged"
        print(f"  {label} task {i}/{len(tasks)} complete", flush=True)
        del fisher
    return acc, state_bytes


def check_formula():
    lam = 30.0
    for dtype, tol in [(torch.float32, 1e-5), (torch.float64, 1e-12)]:
        model = nn.Linear(4, 1, bias=False, dtype=dtype, device=DEVICE)
        name = "weight"
        def d(vals):
            return {name: torch.tensor([vals], device=DEVICE, dtype=dtype)}

        f1, a1 = d([1, 0, 2, 0]), d([0, 1, 2, 3])
        f2, a2 = d([3, 0, 0, 1]), d([4, 5, 6, 7])
        first = merge_state(None, f1, a1)
        assert first[0][name].data_ptr() != f1[name].data_ptr()
        assert first[1][name].data_ptr() != a1[name].data_ptr()
        state = merge_state(first, f2, a2)
        torch.testing.assert_close(state[0][name], d([4, 0, 2, 1])[name], rtol=0, atol=0)
        torch.testing.assert_close(state[1][name], d([3, 5, 2, 7])[name], rtol=0, atol=0)
        assert merged_penalty(model, None, lam).item() == 0
        try:
            merge_state(state, {}, a2)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched keys should be rejected")

        # Multiple tensors, multiple merges, different parameter points, same source snapshots.
        model = nn.Sequential(nn.Linear(7, 5), nn.Linear(5, 2)).to(device=DEVICE, dtype=dtype)
        g = torch.Generator().manual_seed(17)
        fishers, anchors, state = [], [], None
        worst_rel, worst_const = 0.0, 0.0
        for k in range(1, 11):
            f = {n: torch.rand(p.shape, generator=g, dtype=dtype).to(DEVICE)
                 for n, p in model.named_parameters()}
            a = {n: torch.randn(p.shape, generator=g, dtype=dtype).to(DEVICE)
                 for n, p in model.named_parameters()}
            fishers.append(f)
            anchors.append(a)
            state = merge_state(state, f, a)
            if k not in (2, 5, 10):
                continue
            expected = (lam / 2) * sum(
                (fk[n] * (ak[n] - state[1][n]).square()).sum()
                for fk, ak in zip(fishers, anchors, strict=True) for n in fk
            )
            for shift in (0.0, 1.0):
                with torch.no_grad():
                    for p in model.parameters():
                        p.copy_(torch.randn(p.shape, generator=g, dtype=dtype).to(DEVICE) + shift)
                sep = ewc_loss(model, fishers, anchors, lam)
                merged = merged_penalty(model, state, lam)
                gs = torch.autograd.grad(sep, tuple(model.parameters()))
                gm = torch.autograd.grad(merged, tuple(model.parameters()))
                for s, m in zip(gs, gm, strict=True):
                    relative = (s - m).abs().max().item() / max(s.abs().max().item(), 1e-12)
                    assert relative <= tol, (dtype, k, relative)
                    worst_rel = max(worst_rel, relative)
                error = (sep - merged - expected).abs().item() / max(expected.abs().item(), 1.0)
                assert error <= tol, (dtype, k, error)
                worst_const = max(worst_const, error)
        print(f"PASS {dtype}: max gradient relative error={worst_rel:.3e}, "
              f"max constant-check relative error={worst_const:.3e} (limit={tol:g})")


def shuffled_fisher(fisher, generator):
    """Shuffle flat indices within each parameter tensor, not across tensors."""
    return {name: values.reshape(-1).index_select(
                0, torch.randperm(values.numel(), generator=generator).to(values.device)
            ).reshape_as(values)
            for name, values in fisher.items()}


def check_shuffle():
    fisher = {"weight": torch.arange(24, device=DEVICE).reshape(4, 6),
              "bias": torch.arange(50, 56, device=DEVICE)}
    original = {k: v.clone() for k, v in fisher.items()}
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if DEVICE == "cuda" else None
    a, b = (shuffled_fisher(fisher, torch.Generator(device="cpu").manual_seed(17))
            for _ in range(2))
    for name in fisher:
        assert a[name].shape == fisher[name].shape and a[name].device == fisher[name].device
        assert torch.equal(a[name].flatten().sort().values, original[name].flatten().sort().values)
        assert torch.equal(a[name], b[name])
        assert torch.equal(fisher[name], original[name])
    assert not torch.equal(a["weight"], original["weight"])
    assert torch.equal(cpu_rng, torch.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    print("PASS Fisher shuffle: per-tensor values preserved; reproducible; global RNG unchanged")


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def measure(call):
    sync()
    start = time.perf_counter()
    result = call()
    sync()
    return result, time.perf_counter() - start


def summary(acc):
    f = forgetting(acc)
    return {"final_avg_acc_pct": 100 * avg_acc(acc),
            "forgetting_pp": 100 * sum(f) / len(f),
            "mean_new_task_acc_pct": 100 * sum(row[t] for t, row in enumerate(acc)) / len(acc)}


def config(args):
    return {"dataset": "fake" if args.fake else "permuted_mnist", "seed": args.seed,
            "n_tasks": args.tasks, "epochs": args.epochs, "lr": args.lr,
            "lambda": args.lam, "batch_size": args.batch_size,
            "holdout": None if args.fake else args.holdout,
            "device": DEVICE, "torch_version": str(torch.__version__),
            "threads": torch.get_num_threads(), "deterministic_algorithms": True}


def result_name(args, prefix):
    tag = "fake" if args.fake else args.holdout
    return (f"{prefix}_{tag}_t{args.tasks}_e{args.epochs}_lambda{args.lam:g}"
            f"_lr{args.lr:g}_bs{args.batch_size}_seed{args.seed}.json")


def load_baseline(args):
    path = Path(args.baseline_dir) / result_name(args, "merge")
    if not path.is_file() and path.with_suffix(".json.txt").is_file():
        path = path.with_suffix(".json.txt")
    with path.open(encoding="utf-8-sig") as handle:
        record = json.load(handle)
    mismatches = [f"{k}: TN1={record['config'].get(k)!r}, TN2={v!r}"
                  for k, v in config(args).items() if record["config"].get(k) != v]
    if mismatches:
        raise ValueError(f"{path}: baseline mismatch: " + "; ".join(mismatches))
    if not record["comparison"]["within_headline_0_5pp"]:
        raise ValueError(f"{path}: TN1 baseline did not pass its headline check")
    acc = record["merged"]["acc"]
    if len(acc) != args.tasks or any(len(r) != args.tasks or any(not 0 <= v <= 1 for v in r) for r in acc):
        raise ValueError(f"{path}: invalid accuracy matrix")
    return path, acc


def run_shuffle(args, baseline_path, real_acc):
    if args.fake:
        from fakes import fake_tasks
        tasks, classes = fake_tasks("permuted", n_tasks=args.tasks, batch_size=args.batch_size, seed=args.seed)
    else:
        tasks, classes = get_tasks("permuted", n_tasks=args.tasks, batch_size=args.batch_size,
                                   seed=args.seed, holdout=args.holdout)
    model = make_model(args.seed)
    shuffle_seed = (9999999 + args.seed) % (2**63)
    generator = torch.Generator(device="cpu").manual_seed(shuffle_seed)
    print(f"Running shuffled Fisher: seed {args.seed}, {args.tasks} tasks on {DEVICE}", flush=True)
    (acc, state_bytes), seconds = measure(lambda: train_merged(
        model, tasks, classes, args.lam, args.epochs, args.lr,
        fisher_transform=lambda f: shuffled_fisher(f, generator), expected_first_row=real_acc[0]))
    actual, real = summary(acc), summary(real_acc)
    delta = {key: actual[key] - real[key] for key in real}
    cells = [[100 * (acc[t][j] - real_acc[t][j]) if j <= t else None
              for j in range(args.tasks)] for t in range(args.tasks)]
    record = {"config": {**config(args), "shuffle_seed": shuffle_seed,
                         "shuffle_scope": "within each parameter tensor; before consolidation"},
              "baseline_file": baseline_path.name,
              "real_fisher": {**real, "acc": real_acc},
              "shuffled_fisher": {**actual, "acc": acc, "wall_seconds": seconds,
                                  "persistent_penalty_bytes_before_task": state_bytes},
              "comparison": {"shuffled_minus_real": delta, "seen_cell_delta_pp": cells}}
    out = Path(args.out_dir) / result_name(args, "shuffle")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
    for key, value in delta.items():
        print(f"  {key}: real={real[key]:.4f} shuffled={actual[key]:.4f} delta={value:+.4f} pp")
    print(f"Saved: {out}", flush=True)


def run_pair(args):
    if args.fake:
        from fakes import fake_tasks
        tasks, classes = fake_tasks("permuted", n_tasks=args.tasks, batch_size=args.batch_size, seed=args.seed)
    else:
        tasks, classes = get_tasks("permuted", n_tasks=args.tasks, batch_size=args.batch_size,
                                   seed=args.seed, holdout=args.holdout)
    # make_model resets the RNG. Start both methods from the same RNG state/weights;
    # same loaders are reused (project loaders do not own a separate mutable RNG).
    sep_model = make_model(args.seed)
    one_state_bytes = 2 * tensor_bytes(sep_model.parameters())
    print(f"Running separate (repo baseline): {args.tasks} tasks on {DEVICE}", flush=True)
    sep, sep_time = measure(lambda: train_sequential(sep_model, tasks, classes, "ewc",
                                                    args.lam, args.epochs, args.lr))
    del sep_model
    merged_model = make_model(args.seed)
    print("Running merged", flush=True)
    (merged, merged_bytes), merged_time = measure(lambda: train_merged(
        merged_model, tasks, classes, args.lam, args.epochs, args.lr))
    assert len(sep) == len(merged) == args.tasks and all(
        len(row) == args.tasks for matrix in (sep, merged) for row in matrix
    )
    sep_stats, merged_stats = summary(sep), summary(merged)
    delta = {n: merged_stats[n] - sep_stats[n] for n in sep_stats}
    cells = [[100 * (b - a) for a, b in zip(sr, mr, strict=True)]
             for sr, mr in zip(sep, merged, strict=True)]
    worst_seen = max((abs(cells[t][j]), t, j) for t in range(args.tasks) for j in range(t + 1))
    result = {
        "config": config(args),
        "separate": {**sep_stats, "acc": sep, "wall_seconds": sep_time,
                     "persistent_penalty_bytes_before_task": [one_state_bytes * i for i in range(args.tasks)]},
        "merged": {**merged_stats, "acc": merged, "wall_seconds": merged_time,
                   "persistent_penalty_bytes_before_task": merged_bytes},
        "comparison": {"merged_minus_separate": delta, "cell_delta_pp": cells,
                       "max_abs_seen_cell_delta_pp": worst_seen[0],
                       "max_abs_seen_cell_location_1_based": [worst_seen[1] + 1, worst_seen[2] + 1],
                       "max_abs_all_cell_delta_pp": max(abs(v) for row in cells for v in row),
                       "within_headline_0_5pp": all(abs(delta[n]) <= 0.5 + 1e-10
                           for n in ("final_avg_acc_pct", "forgetting_pp"))},
    }
    out = Path(args.out_dir) / result_name(args, "merge")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    for n, s, m in [("Final accuracy (%)", sep_stats["final_avg_acc_pct"], merged_stats["final_avg_acc_pct"]),
                    ("Forgetting (pp)", sep_stats["forgetting_pp"], merged_stats["forgetting_pp"])]:
        print(f"{n}: separate={s:.4f} merged={m:.4f} delta={m-s:+.4f} pp")
    print(f"Max |delta| on seen-task cells: {worst_seen[0]:.4f} pp")
    print(f"Pair within 0.5 pp on both headlines: {result['comparison']['within_headline_0_5pp']}")
    print(f"Saved: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the formula without MNIST")
    mode.add_argument("--fake", action="store_true", help="compare full loops on synthetic data")
    p.add_argument("--tasks", type=int, default=10)
    p.add_argument("--epochs", type=int, default=10)
    seed_option = p.add_mutually_exclusive_group()
    seed_option.add_argument("--seed", type=int, default=0)
    seed_option.add_argument("--seeds", type=int, nargs="+", help="run several seeds sequentially")
    p.add_argument("--shuffle", action="store_true", help="train only shuffled Fisher, using TN1 JSON as baseline")
    p.add_argument("--baseline-dir", default="results_merge")
    p.add_argument("--lam", type=float, default=30)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--holdout", choices=["test", "val"], default="test")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()
    if args.tasks < 2 or args.epochs < 1 or args.batch_size < 1 or not (
        math.isfinite(args.lam) and args.lam >= 0 and math.isfinite(args.lr) and args.lr > 0
    ) or (args.threads is not None and args.threads < 1):
        p.error("need tasks>=2, epochs>=1, batch-size>=1, finite lambda>=0 and lr>0, threads>=1 if set")
    torch.use_deterministic_algorithms(True)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.check:
        check_formula()
        check_shuffle()
        return
    args.out_dir = args.out_dir or ("results_shuffle" if args.shuffle else "results_merge")
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(set(seeds)) != len(seeds):
        p.error("--seeds must not contain duplicates")
    baselines = {}
    try:
        for seed in seeds:
            args.seed = seed
            out = Path(args.out_dir) / result_name(args, "shuffle" if args.shuffle else "merge")
            if out.exists():
                raise ValueError(f"{out} exists; keep it and pass only unfinished seeds, or use a new --out-dir")
            if args.shuffle:
                baselines[seed] = load_baseline(args)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    for seed in seeds:
        args.seed = seed
        if args.shuffle:
            run_shuffle(args, *baselines[seed])
        else:
            run_pair(args)


if __name__ == "__main__":
    main()
