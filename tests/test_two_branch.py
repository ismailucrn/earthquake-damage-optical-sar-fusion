import pytest
import torch

from gated_fusion.models import build_model

STATS = {"mean": 100.0, "std": 40.0, "log": False}


def _batch(b=2, size=256):
    return {"optical": torch.randn(b, 3, size, size), "sar": torch.randn(b, 1, size, size),
            "footprint": (torch.rand(b, 1, size, size) > 0.7).float()}


@pytest.mark.parametrize("fusion", ["fixed", "gate"])
def test_two_branch_shape_and_weights(fusion):
    m = build_model({"name": "two_branch", "fusion": fusion, "encoder_weights": None}, 3, sar_stats=STATS)
    out = m(_batch())
    assert out.shape == (2, 3, 256, 256)
    w = m.last_weights
    assert w.shape == (2, 2) and torch.allclose(w.sum(1), torch.ones(2))
    assert torch.allclose(w, torch.full_like(w, 0.5))  # gate starts at equal weights


def test_gate_receives_gradient():
    m = build_model({"name": "two_branch", "fusion": "gate", "encoder_weights": None}, 3, sar_stats=STATS)
    m(_batch(size=128)).mean().backward()
    assert m.gate.mlp[-1].weight.grad.abs().sum() > 0


def test_fixed_fusion_has_no_gate():
    m = build_model({"name": "two_branch", "fusion": "fixed", "encoder_weights": None}, 3, sar_stats=STATS)
    assert m.gate is None
