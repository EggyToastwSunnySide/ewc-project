import torch
from common import DEVICE, make_model
from data import get_tasks
from fisher import compute_fisher

tasks, classes = get_tasks("permuted", 10, seed=0, holdout="val")
t0 = tasks[0]
print("type(tasks[0]):", type(t0))
if isinstance(t0, (tuple, list)):
    print("len:", len(t0), [type(t) for t in t0])
    loader = t0[0]
elif isinstance(t0, dict):
    print("keys:", list(t0.keys()))
    loader = t0.get("train", next(iter(t0.values())))
else:
    loader = getattr(t0, "train", t0)
print("classes[0]:", classes[0])

model = make_model(0).to(DEVICE)
F = compute_fisher(model, loader, classes[0], n_samples=1000)

print(f"\n{'tham so':25s} {'shape':18s} {'min':>10s} {'mean':>10s} {'max':>10s}")
for n, f in F.items():
    print(f"{n:25s} {str(tuple(f.shape)):18s} {f.min().item():10.2e} {f.mean().item():10.2e} {f.max().item():10.2e}")

flat = torch.cat([f.flatten() for f in F.values()])
print("\nTong so trong so:", flat.numel())
print("Ti le trong so co F < 1e-8 (%):", (flat < 1e-8).float().mean().item() * 100)