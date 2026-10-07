"""Tests for common.py. CPU or GPU, no network."""
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from common import DEVICE, make_model, mask_logits

EXPECTED_SHAPES = {
    "1.weight": (400, 784), "1.bias": (400,),
    "3.weight": (400, 400), "3.bias": (400,),
    "5.weight": (10, 400), "5.bias": (10,),
}


def test_forward_shape_dtype():
    out = make_model()(torch.zeros(4, 1, 28, 28, device=DEVICE))
    assert out.shape == (4, 10)
    assert out.dtype == torch.float32


def test_parameter_names_shapes_count():
    m = make_model()
    assert {n: tuple(p.shape) for n, p in m.named_parameters()} == EXPECTED_SHAPES
    assert sum(p.numel() for p in m.parameters()) == 478410


def test_seeding():
    a, b, c = (dict(make_model(s).named_parameters()) for s in (0, 0, 1))
    assert all(torch.equal(a[n], b[n]) for n in a)
    assert not all(torch.equal(a[n], c[n]) for n in a)


def test_parameters_on_device():
    assert all(p.device.type == torch.device(DEVICE).type for p in make_model().parameters())


def test_mask_two_classes():
    x = torch.zeros(1, 10, device=DEVICE)
    out = mask_logits(x, [2, 3])
    finite = torch.isfinite(out[0])
    assert finite.nonzero().flatten().tolist() == [2, 3]
    assert torch.equal(x, torch.zeros(1, 10, device=DEVICE))


def test_mask_all_classes_is_identity():
    x = torch.randn(3, 10, device=DEVICE)
    assert torch.equal(mask_logits(x, list(range(10))), x)


def test_mask_gradient():
    x = torch.randn(2, 10, requires_grad=True)
    loss = F.cross_entropy(mask_logits(x, [2, 3]), torch.tensor([2, 3]))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(x.grad).all()
    masked = [c for c in range(10) if c not in (2, 3)]
    assert (x.grad[:, masked] == 0).all()
    assert (x.grad[:, [2, 3]] != 0).all()


@pytest.mark.parametrize("classes", [[], [10]])
def test_mask_invalid_classes(classes):
    with pytest.raises(ValueError):
        mask_logits(torch.zeros(1, 10), classes)


def test_import_has_no_side_effects(tmp_path):
    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, "PYTHONPATH": here + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, "-c", "import common"], cwd=tmp_path, env=env, check=True)
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "results").exists()
