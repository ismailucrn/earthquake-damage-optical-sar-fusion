import numpy as np
import pytest
import torch

from gated_fusion.corruptions import (CorruptionAugment, SarScale, apply_corruption, corruption_grid,
                                      optical_cloud, sar_shift, sar_speckle, shift_image)
from gated_fusion.quality_signals import alignment, log_enl, signals

SCALE = SarScale(mean=100.0, std=40.0, log=False)


def _structured_batch(b=2, size=128, seed=0):
    """Optical and SAR that share edges (blocks), so alignment is measurable."""
    g = torch.Generator().manual_seed(seed)
    base = torch.zeros(b, 1, size, size)
    for i in range(b):
        for _ in range(12):
            y, x = torch.randint(0, size - 20, (2,), generator=g)
            base[i, :, y : y + 16, x : x + 16] = 1.0
    raw_sar = 60 + 120 * base  # intensity, then normalised
    return {"optical": base.repeat(1, 3, 1, 1) * 2 - 1, "sar": SCALE.to_norm(raw_sar),
            "footprint": base, "target": torch.zeros(b, size, size, dtype=torch.long)}


def test_shift_image_moves_content():
    x = torch.zeros(1, 1, 8, 8)
    x[..., 2, 3] = 1
    y = shift_image(x, 1, -2)
    assert y[..., 3, 1] == 1 and y.sum() == 1


@pytest.mark.parametrize("cond", corruption_grid(), ids=lambda c: c["name"])
def test_grid_preserves_shape_dtype_and_labels(cond):
    batch = _structured_batch()
    out = apply_corruption(batch, cond["kind"], cond["severity"], SCALE, seed=1)
    for k in ("optical", "sar", "footprint"):
        assert out[k].shape == batch[k].shape and out[k].dtype == batch[k].dtype
        assert torch.isfinite(out[k]).all()
    assert out["footprint"] is batch["footprint"] and out["target"] is batch["target"]


def test_zero_severity_is_identity():
    batch = _structured_batch()
    assert sar_shift(batch, 0)["sar"] is batch["sar"]
    assert optical_cloud(batch, 0)["optical"] is batch["optical"]
    assert apply_corruption(batch, "clean", 0, SCALE) is batch


def test_seeded_corruptions_are_reproducible():
    batch = _structured_batch()
    for kind, sev in [("sar_shift", 8), ("sar_speckle", 2), ("optical_cloud", 0.3)]:
        a = apply_corruption(batch, kind, sev, SCALE, seed=7)
        b = apply_corruption(batch, kind, sev, SCALE, seed=7)
        key = "optical" if kind == "optical_cloud" else "sar"
        assert torch.equal(a[key], b[key]), kind


def test_speckle_keeps_mean_intensity():
    batch = _structured_batch(b=1, size=256)
    raw = SCALE.to_raw(batch["sar"])
    noisy = SCALE.to_raw(sar_speckle(batch, 4, SCALE, seed=3)["sar"])
    assert abs(noisy.mean().item() / raw.mean().item() - 1) < 0.03


def test_cloud_fraction_close_to_target():
    batch = _structured_batch(b=1, size=128)
    out = optical_cloud(batch, 0.3, seed=2)
    changed = (out["optical"] != batch["optical"]).any(1).float().mean().item()
    assert 0.2 < changed < 0.6


def test_alignment_drops_when_sar_shifted():
    batch = _structured_batch(b=1, size=256)
    ncc0, peak, shift = alignment(batch["optical"], batch["sar"])
    shifted = sar_shift(batch, 12, seed=0)
    ncc0_s, peak_s, shift_s = alignment(shifted["optical"], shifted["sar"])
    assert ncc0_s < ncc0 - 0.1
    assert shift < 0.2 and shift_s > 0.4


def test_enl_drops_with_speckle():
    batch = _structured_batch(b=1, size=256)
    clean = log_enl(SCALE.to_raw(batch["sar"]))
    noisy = log_enl(SCALE.to_raw(sar_speckle(batch, 2, SCALE, seed=0)["sar"]))
    assert noisy < clean


def test_missing_flags():
    batch = _structured_batch()
    s = signals(apply_corruption(batch, "optical_missing", 1, SCALE), SCALE)
    assert s[:, 4].tolist() == [1, 1] and s[:, 5].tolist() == [0, 0]
    s = signals(apply_corruption(batch, "sar_missing", 1, SCALE), SCALE)
    assert s[:, 5].tolist() == [1, 1] and s[:, 4].tolist() == [0, 0]
    assert torch.isfinite(s).all()


def test_augment_is_seeded_and_changes_inputs():
    cfg = {"sar_shift": {"p": 1.0, "max_px": 8}, "sar_speckle": {"p": 1.0, "looks": [1, 4]}}
    batch = _structured_batch()
    a = CorruptionAugment(cfg, SCALE, seed=0)(batch)
    b = CorruptionAugment(cfg, SCALE, seed=0)(batch)
    assert torch.equal(a["sar"], b["sar"]) and not torch.equal(a["sar"], batch["sar"])
    assert CorruptionAugment(None, SCALE)(batch) is batch


def test_gate_target_rules():
    from gated_fusion.corruptions import gate_target
    assert gate_target([]) is None
    wo, ws = gate_target([("sar_missing", 1)])
    assert ws == pytest.approx(0.05) and wo == pytest.approx(0.95)
    wo, ws = gate_target([("optical_missing", 1)])
    assert wo == pytest.approx(0.05)
    wo, ws = gate_target([("sar_speckle", 1)])
    assert ws < 0.5 < wo
    wo, ws = gate_target([("sar_speckle", 8)])
    assert wo == pytest.approx(0.5)
    wo, ws = gate_target([("optical_swap", 1)])
    assert wo < 0.2


def test_single_mode_one_corruption_and_mask():
    cfg = {"mode": "single", "p_any": 1.0, "sar_missing": {"weight": 1}, "optical_missing": {"weight": 1}}
    batch = _structured_batch(b=4)
    out = CorruptionAugment(cfg, SCALE, seed=0)(batch)
    assert out["gate_mask"].tolist() == [1, 1, 1, 1]
    for i in range(4):
        opt_gone = out["optical"][i].std() < 1e-6
        sar_gone = out["sar"][i].std() < 1e-6
        assert opt_gone != sar_gone  # exactly one modality removed
        assert (out["gate_target"][i, 0] < 0.5) == bool(opt_gone)
    none = CorruptionAugment({"mode": "single", "p_any": 0.0, "sar_missing": {}}, SCALE)(batch)
    assert none["gate_mask"].sum() == 0
