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


def test_gate_supervision_loss_pulls_towards_target():
    from gated_fusion.losses import gate_supervision_loss
    torch.manual_seed(0)  # lr 1.0 overshot for ~1 in 15 random inits; seeded and lr 0.3 passed 30/30 inits
    m = build_model({"name": "two_branch", "fusion": "gate", "encoder_weights": None}, 3, sar_stats=STATS)
    opt = torch.optim.SGD(m.gate.parameters(), lr=0.3)
    batch = _batch(size=64)
    target = torch.tensor([[0.95, 0.05], [0.95, 0.05]])
    for _ in range(20):
        m(batch)
        loss = gate_supervision_loss(m.weights_for_loss, target, torch.ones(2))
        opt.zero_grad(); loss.backward(); opt.step()
    m(batch)
    assert (m.last_weights[:, 0] > 0.7).all()


@pytest.mark.parametrize("fusion", ["fixed", "gate"])
def test_heterogeneous_encoders(fusion):
    m = build_model({"name": "two_branch", "fusion": fusion, "encoder_weights": None,
                     "sar_encoder": "efficientnet-b2"}, 3, sar_stats=STATS)
    assert type(m.sar_encoder).__name__ != type(m.opt_net.encoder).__name__
    assert any(not isinstance(p, torch.nn.Identity) for p in m.sar_proj)
    out = m(_batch(size=128))
    assert out.shape == (2, 3, 128, 128)
    assert torch.allclose(m.last_weights.sum(1), torch.ones(2))
    out.mean().backward()
    assert m.sar_encoder._conv_stem.weight.grad is not None


def test_same_encoder_keeps_old_checkpoint_keys():
    m = build_model({"name": "two_branch", "fusion": "gate", "encoder_weights": None}, 3, sar_stats=STATS)
    assert all(isinstance(p, torch.nn.Identity) for p in m.sar_proj)
    assert not any(k.startswith("sar_proj") for k in m.state_dict())
