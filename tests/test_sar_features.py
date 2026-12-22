import torch

from gated_fusion.corruptions import SarScale
from gated_fusion.models import build_model
from gated_fusion.models.sar_features import CHANNELS, SarFeatures, sar_feature_maps


def test_constant_tile_has_no_texture_or_edges():
    f = sar_feature_maps(torch.full((1, 1, 64, 64), 50.0))
    assert f.shape == (1, 4, 64, 64)
    assert torch.allclose(f[:, 2], torch.zeros(1, 64, 64), atol=1e-4)  # cv
    assert torch.allclose(f[:, 3], torch.zeros(1, 64, 64), atol=1e-4)  # roa


def test_step_edge_and_speckle():
    x = torch.full((1, 1, 64, 64), 20.0)
    x[..., 32:] = 120.0
    roa = sar_feature_maps(x)[0, 3]
    assert roa[:, 30:34].mean() > 0.5 and roa[:, :20].max() < 1e-3  # edge found, flat area silent
    g = torch.Generator().manual_seed(0)
    smooth = torch.full((1, 1, 64, 64), 80.0)
    speckled = smooth * (-torch.log(torch.rand(1, 1, 64, 64, generator=g).clamp_min(1e-9)))  # L=1 intensity
    f_s, f_n = sar_feature_maps(smooth), sar_feature_maps(speckled)
    assert f_n[:, 2].mean() > f_s[:, 2].mean() + 0.5  # cv rises with speckle
    assert f_n[:, 1].std() < f_n[:, 0].std()  # Lee filter reduces speckle


def test_module_and_model_shapes():
    sf = SarFeatures(SarScale(46.4, 39.1)).eval()
    out = sf(torch.randn(2, 1, 32, 32))
    assert out.shape == (2, len(CHANNELS), 32, 32)
    m = build_model({"name": "two_branch", "fusion": "gate", "encoder_weights": None, "sar_features": True}, 3,
                    sar_stats={"mean": 46.4, "std": 39.1, "log": False})
    batch = {"optical": torch.randn(2, 3, 256, 256), "sar": torch.randn(2, 1, 256, 256),
             "footprint": (torch.rand(2, 1, 256, 256) > 0.5).float()}
    y = m(batch)
    assert y.shape == (2, 3, 256, 256)
    assert torch.allclose(m.last_weights.sum(1), torch.ones(2))
    y.mean().backward()  # differentiable w.r.t. the encoders
    m.eval()
    assert m({**batch, "sar": torch.zeros_like(batch["sar"])}).isfinite().all()  # missing SAR


def test_cross_modal_loss():
    from gated_fusion.losses import cross_modal_loss
    z = torch.randn(1, 8, 4, 4)
    intact = torch.zeros(1, 16, 16, dtype=torch.long)
    assert cross_modal_loss(z, z, intact) < 1e-5  # aligned intact: no loss
    assert cross_modal_loss(z, -z, intact) > 1.9
    destroyed = torch.full((1, 16, 16), 2, dtype=torch.long)
    assert abs(cross_modal_loss(z, z, destroyed, margin=0.3) - 0.7) < 1e-4  # identical on damage: penalised
    assert cross_modal_loss(z, -z, destroyed) == 0
    bg = torch.full((1, 16, 16), 255, dtype=torch.long)
    assert cross_modal_loss(z, -z, bg) == 0
    assert cross_modal_loss(z, -z, intact, sample_mask=torch.zeros(1)) == 0  # corrupted sample skipped


def test_cross_modal_heads():
    m = build_model({"name": "two_branch", "fusion": "gate", "encoder_weights": None, "sar_features": True,
                     "cross_modal_dim": 16, "cross_modal_scale": 4}, 3, sar_stats={"mean": 46.4, "std": 39.1})
    batch = {"optical": torch.randn(2, 3, 128, 128), "sar": torch.randn(2, 1, 128, 128),
             "footprint": torch.ones(2, 1, 128, 128)}
    m.train()(batch)
    zo, zs = m.cross_modal_pair
    assert zo.shape == zs.shape == (2, 16, 8, 8)
