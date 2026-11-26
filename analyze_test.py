"""Aggregate the TEST run of perturb_exp.py (one JSON per model seed, seeds 0 1 2) and apply decision_rules.md.

  python analyze_test.py
Reads results/perturb/permuted_ewc_lam30_test_e10_lr0.1_t10_s{0,1,2}_ns3_n*.json (one perturb_exp.py run per seed).
Writes results/perturb_summary.md, results/perturb_summary.json, figures_ewc/fig_main.png, figures_ewc/fig_supp.png.
Optional: results/perturb/noise_norms_seed{s}.json (measured ||eps|| per evaluation); the noise-norm check is skipped without it.
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(HERE, "results", "perturb")
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures_ewc")
SEEDS = [0, 1, 2]
MODES = ["uniform", "inv_fisher", "fisher", "uniform_pos", "inv_fisher_pos", "zero_only"]
R12_NORMS, R4_NORMS = [10.0, 20.0, 30.0, 50.0, 70.0], [10.0, 20.0, 30.0, 50.0]

# ------------------------------------------------------------------ load
recs = {}
for s in SEEDS:
    hits = glob.glob(os.path.join(IN, f"permuted_ewc_lam30_test_e10_lr0.1_t10_s{s}_ns3_n*.json"))
    assert len(hits) == 1, (s, hits)
    recs[s] = json.load(open(hits[0]))
norms = recs[0]["norms"]
assert all(r["norms"] == norms and r["args"]["modes"] == MODES for r in recs.values())
NS = recs[0]["args"]["noise_seeds"]
base = np.array([recs[s]["base"][0] for s in SEEDS])                      # per model seed

runs = {s: {(m, n, ns): v for m, n, _, ns, v in recs[s]["runs"]} for s in SEEDS}
# acc[s][mode][norm]: mean over old tasks, then over noise seeds
acc = {s: {m: {n: float(np.mean([np.mean(runs[s][(m, n, ns)]) for ns in range(NS)])) for n in norms}
           for m in MODES} for s in SEEDS}
A = {m: {n: np.array([acc[s][m][n] for s in SEEDS]) for n in norms} for m in MODES}   # vector over seeds


def ms(x):
    return float(np.mean(x)), float(np.std(x, ddof=1))


# ------------------------------------------------------------------ rules
def paired_rule(a, b):
    rows, ok = [], True
    for n in norms:
        d = A[a][n] - A[b][n]
        mu, sd = ms(d)
        used = n in R12_NORMS
        p = mu > 0 and mu > 2 * sd
        ok &= p or not used
        rows.append({"norm": n, "per_seed": d.tolist(), "mean": mu, "std": sd, "used": used, "pass": p})
    return rows, ok


r1_rows, R1 = paired_rule("inv_fisher", "uniform")
r2_rows, R2 = paired_rule("inv_fisher_pos", "uniform_pos")
b_mean = float(base.mean())
drop_zero = 100 * (b_mean - A["zero_only"][100.0].mean())
drop_upos = 100 * (b_mean - A["uniform_pos"][100.0].mean())
R3 = drop_zero < 5 and drop_upos > 50
r4_rows = [{"norm": n, "inv": A["inv_fisher"][n].mean(), "uni": A["uniform"][n].mean(), "fis": A["fisher"][n].mean()}
           for n in R4_NORMS]
for r in r4_rows:
    r["pass"] = bool(r["inv"] > r["uni"] > r["fis"])
R4 = all(r["pass"] for r in r4_rows)

# ------------------------------------------------------------------ sanity
zero_ok, zero_maxdiff = True, 0.0
for s in SEEDS:
    for m in MODES:
        for ns in range(NS):
            v = float(np.mean(runs[s][(m, 0.0, ns)]))
            zero_ok &= v == recs[s]["base"][0]
            zero_maxdiff = max(zero_maxdiff, abs(v - recs[s]["base"][0]))
noise_rel_modes, noise_rel_target = 0.0, 0.0
noise_files = [os.path.join(IN, f"noise_norms_seed{s}.json") for s in SEEDS]
have_noise = all(os.path.exists(p) for p in noise_files)
for p in noise_files if have_noise else []:
    v = np.array(json.load(open(p)))
    v = v.reshape(9, len(MODES), len(norms), NS)                          # loop order of perturb_exp_v2.main
    for k, n in enumerate(norms):
        if n == 0:
            assert np.all(v[:, :, k] == 0)
            continue
        x = v[:, :, k]
        noise_rel_modes = max(noise_rel_modes, float(((x.max(1) - x.min(1)) / n).max()))
        noise_rel_target = max(noise_rel_target, float((np.abs(x - n) / n).max()))
if not have_noise:                       # check skipped: null in JSON, not a misleading 0.0
    noise_rel_modes = noise_rel_target = None

zf = {}
for s in SEEDS:
    for j, d in recs[s]["zero_frac"][str(s)].items():
        for name, f in d.items():
            zf.setdefault(name, []).append(f)
zf = {k: float(np.mean(v)) for k, v in zf.items()}
n_par = {"1.weight": 313600, "1.bias": 400, "3.weight": 160000, "3.bias": 400, "5.weight": 4000, "5.bias": 10}
zf_all = sum(zf[k] * n_par[k] for k in n_par) / sum(n_par.values())

# ------------------------------------------------------------------ write tables
P = lambda x: f"{100 * x:.2f}"   # noqa: E731
L = ["# Kết quả TEST: nhiễu trọng số theo Fisher", "",
     f"Cấu hình: permuted, ewc, λ=30, lr=0.1, 10 epoch, 10 task, seed mô hình {SEEDS}, {NS} seed nhiễu / mô hình. "
     "Mean ± std qua **n = 3 seed mô hình** (ddof=1); mỗi seed mô hình đã lấy trung bình qua các seed nhiễu và 9 task cũ. "
     "n = 3 là nhỏ: std rất kém ổn định.", "",
     f"Baseline (không nhiễu): {P(base.mean())} ± {P(base.std(ddof=1))} % (theo seed: {', '.join(P(b) for b in base)})", "",
     "## (a) Độ chính xác trên task cũ (%), mean ± std qua seed mô hình", "",
     "| norm | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
for n in norms:
    L.append(f"| {n:g} | " + " | ".join(f"{P(ms(A[m][n])[0])} ± {P(ms(A[m][n])[1])}" for m in MODES) + " |")
for name, rows, ok in [("R1: inv_fisher − uniform", r1_rows, R1), ("R2: inv_fisher_pos − uniform_pos", r2_rows, R2)]:
    L += ["", f"## (b) {name} (điểm %), hiệu theo seed mô hình", "",
          "| norm | theo seed | mean ± std | 2·std | dùng cho luật | đạt |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['norm']:g} | {', '.join(P(x) for x in r['per_seed'])} | {P(r['mean'])} ± {P(r['std'])} | "
                 f"{P(2 * r['std'])} | {'có' if r['used'] else 'không'} | {'✓' if r['pass'] else '✗'} |")
    L.append(f"\n**{name.split(':')[0]}: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}**")
L += ["", "## R3: zero_only so với uniform_pos ở norm 100", "",
      f"Giảm so với baseline: zero_only {drop_zero:.2f} điểm % (ngưỡng < 5), uniform_pos {drop_upos:.2f} điểm % (ngưỡng > 50). "
      f"**R3: {'ĐẠT' if R3 else 'KHÔNG ĐẠT'}**", "",
      "## R4: thứ tự inv_fisher > uniform > fisher", "", "| norm | inv_fisher | uniform | fisher | đạt |", "|---|---|---|---|---|"]
for r in r4_rows:
    L.append(f"| {r['norm']:g} | {P(r['inv'])} | {P(r['uni'])} | {P(r['fis'])} | {'✓' if r['pass'] else '✗'} |")
L += [f"\n**R4: {'ĐẠT' if R4 else 'KHÔNG ĐẠT'}**", "",
      "## (e) Tỉ lệ F == 0 (trung bình qua 3 seed × 9 task cũ)", "", "| tham số | weight | bias |", "|---|---|---|"]
for layer in ("1", "3", "5"):
    L.append(f"| lớp {layer} | {zf[layer + '.weight']:.2%} | {zf[layer + '.bias']:.2%} |")
L += [f"\nToàn bộ tham số: {zf_all:.2%}", "", "## Kiểm tra", "",
      f"- Norm 0 = baseline cho mọi seed × mode × seed nhiễu: {'đúng (bằng tuyệt đối)' if zero_ok else 'SAI'}, "
      f"max |chênh| = {zero_maxdiff:.2e}",
      f"- Chuẩn nhiễu thực tế giữa các mode: max chênh tương đối = {noise_rel_modes:.2e}; "
      f"so với norm mục tiêu: {noise_rel_target:.2e} (sai số float32 khi lưu θ*+ε)" if have_noise else
      "- Chuẩn nhiễu thực tế: không kiểm tra (không có noise_norms_seed*.json)"]
open(os.path.join(OUT, "perturb_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump({"base": base.tolist(), "acc": {m: {str(n): A[m][n].tolist() for n in norms} for m in MODES},
           "R1": [R1, r1_rows], "R2": [R2, r2_rows], "R3": [R3, drop_zero, drop_upos], "R4": [R4, r4_rows],
           "zero_frac": zf, "zero_frac_all": zf_all, "norm0_equals_base": zero_ok,
           "noise_rel_modes": noise_rel_modes, "noise_rel_target": noise_rel_target},
          open(os.path.join(OUT, "perturb_summary.json"), "w"), indent=1, default=lambda o: o.item())   # numpy scalars
print("\n".join(L))

# ------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"          # dataviz reference slots 1-3, validated
INK, INK2, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
LABELS = {"uniform": "uniform", "inv_fisher": "inv_fisher", "fisher": "fisher (đối chứng)",
          "uniform_pos": "uniform_pos", "inv_fisher_pos": "inv_fisher_pos", "zero_only": "zero_only (chẩn đoán)"}


def figure(series, title, path):
    rc = {"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
          "xtick.color": INK2, "ytick.color": INK2}
    with matplotlib.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.4, 4.0), facecolor=SURF)
        ax.set_facecolor(SURF)
        x = np.array(norms)
        ax.axhline(100 * b_mean, color=INK2, lw=1, ls=":", zorder=1)
        ax.text(x[-1], 100 * b_mean + 1.2, f"baseline (không nhiễu) {P(b_mean)}%", ha="right", va="bottom",
                color=INK2, fontsize=8)
        ends = []
        for m, color, ls in series:
            mu = np.array([100 * A[m][n].mean() for n in norms])
            sd = np.array([100 * A[m][n].std(ddof=1) for n in norms])
            ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(x, mu, color=color, lw=2, ls=ls, marker="o", ms=4.5, mec=SURF, mew=1, label=LABELS[m], zorder=3)
            ends.append([mu[-1], LABELS[m].split(" ")[0]])
        ends.sort()
        for k in range(1, len(ends)):                       # keep end labels >= 5 points apart
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 5)
        for y, name in ends:
            ax.annotate(name, (x[-1], y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
        ax.set_xlabel("Chuẩn L2 của nhiễu ‖ε‖₂")
        ax.set_ylabel("Độ chính xác trung bình trên task cũ (%)")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, 100)
        ax.set_xlim(-2, x[-1] + 2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(loc="lower left", frameon=False)
        fig.text(0.01, 0.01, "Dải màu: ± std qua 3 seed mô hình. Permuted-MNIST, EWC λ=30, 10 task, tập test.",
                 fontsize=7, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 0.93, 1))
        fig.savefig(path, dpi=200, facecolor=SURF)
        plt.close(fig)


figure([("uniform", BLUE, "-"), ("inv_fisher", ORANGE, "-"), ("fisher", AQUA, "--")],
       "Nhiễu cùng chuẩn L2: đều vs. dồn vào trọng số Fisher thấp", os.path.join(FIG, "fig_main.png"))
figure([("uniform_pos", BLUE, "-"), ("inv_fisher_pos", ORANGE, "-"), ("zero_only", AQUA, "--")],
       "Đối chứng chỉ trên trọng số F > 0, và nhiễu chỉ trên F = 0", os.path.join(FIG, "fig_supp.png"))
print("figures saved to", FIG)
