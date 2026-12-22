import numpy as np
import torch

from gated_fusion.models import build_model
from gated_fusion.representation import branch_features, linear_cka, sample_positions


def test_linear_cka_properties():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 16))
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    assert abs(linear_cka(x, x) - 1) < 1e-9
    assert abs(linear_cka(x, 3.0 * x @ q) - 1) < 1e-9  # rotation + isotropic scaling
    assert linear_cka(x, rng.normal(size=(500, 8))) < 0.1  # unrelated, different width
    assert 0.3 < linear_cka(x, x[:, :8]) < 1.0


def test_branch_features_and_sampling():
    m = build_model({"name": "two_branch", "fusion": "gate", "encoder_weights": None, "sar_encoder": "efficientnet-b2"},
                    3, sar_stats={"mean": 0.0, "std": 1.0, "log": False}).eval()
    batch = {"optical": torch.randn(2, 3, 128, 128), "sar": torch.randn(2, 1, 128, 128),
             "footprint": (torch.rand(2, 1, 128, 128) > 0.5).float()}
    f_opt, f_sar = branch_features(m, batch)
    assert len(f_opt) == len(f_sar) == 5
    assert all(a.shape == b.shape for a, b in zip(f_opt, f_sar))  # projected to the optical widths
    g = torch.Generator().manual_seed(0)
    s = sample_positions(f_opt, batch["footprint"], 16, g)
    assert [t.shape[0] for t in s] == [32] * 5
