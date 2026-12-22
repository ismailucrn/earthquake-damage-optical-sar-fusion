"""Test-time combinations (ensemble, flip TTA, fallback router) and the evidence gate-target policy."""
import json
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import ROOT
from gated_fusion.corruptions import gate_target
from gated_fusion.models.combine import FallbackRouter, FlipTTA, ProbEnsemble


class Const(nn.Module):
    """Logits that do not depend on the input; optional fixed gate weights."""

    def __init__(self, logits, w=None):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.w = None if w is None else torch.tensor(w, dtype=torch.float32)
        self.last_weights = None

    def forward(self, batch):
        b, _, h, w = batch["sar"].shape
        if self.w is not None:
            self.last_weights = self.w.expand(b, 2).clone()
        return self.logits[None, :, None, None].expand(b, -1, h, w).clone()


class PixelNet(nn.Module):
    """Per-pixel model (flip-equivariant), so TTA must return the same probabilities."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 3, 1)

    def forward(self, batch):
        return self.conv(torch.cat([batch["optical"], batch["sar"]], 1))


def _batch(b=2, h=8, w=8):
    g = torch.Generator().manual_seed(0)
    return {"optical": torch.randn(b, 3, h, w, generator=g), "sar": torch.randn(b, 1, h, w, generator=g),
            "footprint": torch.ones(b, 1, h, w)}


def test_ensemble_averages_probabilities_and_weights():
    a, b = Const([2.0, 0.0, 0.0], [0.8, 0.2]), Const([0.0, 2.0, 0.0], [0.4, 0.6])
    ens = ProbEnsemble([a, b])
    p = F.softmax(ens(_batch()), 1)
    expect = (F.softmax(torch.tensor([2.0, 0, 0]), 0) + F.softmax(torch.tensor([0, 2.0, 0]), 0)) / 2
    assert torch.allclose(p[0, :, 0, 0], expect, atol=1e-5)
    assert torch.allclose(ens.last_weights, torch.tensor([[0.6, 0.4], [0.6, 0.4]]))
    with pytest.raises(ValueError):
        ProbEnsemble([])


def test_flip_tta_is_identity_for_equivariant_model_and_keeps_shape():
    torch.manual_seed(0)
    net = PixelNet().eval()
    batch = _batch(h=6, w=10)
    p_tta = F.softmax(FlipTTA(net)(batch), 1)
    p = F.softmax(net(batch), 1)
    assert p_tta.shape == p.shape
    assert torch.allclose(p_tta, p, atol=1e-5)
    assert torch.allclose(p_tta.sum(1), torch.ones_like(p_tta.sum(1)), atol=1e-5)


def test_flip_tta_undoes_flips_for_position_dependent_model():
    class Left(nn.Module):  # class 0 on the left half, class 1 on the right half of the input as given
        def forward(self, batch):
            b, _, h, w = batch["sar"].shape
            x = torch.zeros(b, 3, h, w)
            x[:, 0, :, : w // 2] = 5 + batch["sar"][:, 0, :, : w // 2] * 0
            x[:, 1, :, w // 2:] = 5
            return x

    p = F.softmax(FlipTTA(Left())(_batch(b=1, h=4, w=4)), 1)
    # the horizontal flip is flipped back, so the left half stays class 0 in every view
    assert (p[0, 0, :, :2] > 0.6).all() and (p[0, 1, :, 2:] > 0.6).all()


def test_fallback_router_uses_fallback_only_on_missing_sar():
    primary, fb = Const([3.0, 0.0, 0.0], [0.3, 0.7]), Const([0.0, 0.0, 3.0])
    router = FallbackRouter(primary, fb, watch="sar")
    batch = _batch()
    batch["sar"][1] = 0.0  # tile 1: SAR missing
    pred = router(batch).argmax(1)
    assert (pred[0] == 0).all() and (pred[1] == 2).all()
    assert router.last_routed.tolist() == [False, True]
    assert torch.allclose(router.last_weights, torch.tensor([[0.3, 0.7], [1.0, 0.0]]))
    with pytest.raises(ValueError):
        FallbackRouter(primary, fb, watch="clouds")


def test_evidence_policy_leaves_sar_degradations_unsupervised():
    assert gate_target([("sar_speckle", 1)], policy="evidence") is None
    assert gate_target([("sar_shift", 16.0)], policy="evidence") is None
    assert gate_target([("sar_speckle", 1)]) is not None  # default policy still supervises
    w_opt, w_sar = gate_target([("sar_missing", 1)], policy="evidence")
    assert w_opt > 0.9 and abs(w_opt + w_sar - 1) < 1e-9
    assert gate_target([("optical_missing", 1)], policy="evidence") == gate_target([("optical_missing", 1)])
    with pytest.raises(ValueError):
        gate_target([("sar_missing", 1)], policy="nope")


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True, cwd=ROOT)


def test_combo_runs_through_grid_and_selective(synthetic_data, tmp_path):
    res = tmp_path / "res"
    common = [f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
              "device=cpu", "model.encoder_weights=null", "train.iters=2", "train.batch_size=2", "train.crop_size=32",
              "train.workers=0", "train.amp=false", "train.eval_every=2", "train.log_every=1", "eval.batch_size=1"]
    for cfg, name in (("gated_v2", "final_gated_s0"), ("gated_v2", "final_gated_s1"), ("optical_only", "final_optical_only_s0")):
        _run(ROOT / "scripts/train.py", "--config", ROOT / f"configs/{cfg}.yaml", "--run-dir", res / name, "--set", *common)
    _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/gated_v2.yaml", "--run-dir", res / "ev", "--set", *common,
         "train.corruptions.gate_target_policy=evidence")
    _run(ROOT / "scripts/eval_combos.py", "--results", res, "--cache", synthetic_data["cache"], "--device", "cpu",
         "--splits", "val", "--combo", "gated_ens_fb=final_gated_s0,final_gated_s1:tta:fallback=final_optical_only_s0")
    run = res / "final_gated_ens_fb_s0"
    meta = json.loads((run / "run_meta.json").read_text())
    assert meta["combo"]["members"] == ["final_gated_s0", "final_gated_s1"] and meta["combo"]["tta"]
    grid = json.loads((run / "grid_val.json").read_text())
    assert 0 <= grid["clean"]["pixel"]["mIoU"] <= 1
    assert grid["sar_missing"]["gate"]["w_opt_mean"] == pytest.approx(1.0)  # every tile routed to optical
    assert (run / "selective_val.json").exists()


def test_representation_similarity_script(synthetic_data, tmp_path):
    res = tmp_path / "res"
    common = [f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
              "device=cpu", "model.encoder_weights=null", "train.iters=1", "train.batch_size=2", "train.crop_size=32",
              "train.workers=0", "train.amp=false", "train.eval_every=1", "train.log_every=1", "eval.batch_size=1"]
    for name in ("a_s0", "a_s1"):
        _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/gated_v2.yaml", "--run-dir", res / name, "--set", *common)
    out = tmp_path / "rep.json"
    _run(ROOT / "scripts/representation_similarity.py", "--results", res, "--runs", "a_s0", "--pairs", "a_s0:a_s1",
         "--tiles", "2", "--per-tile", "8", "--device", "cpu", "--out", out)
    rep = json.loads(out.read_text())
    assert len(rep["opt_vs_sar"]["a_s0"]) == 5 and len(rep["pairs"]["a_s0:a_s1"]["sar"]) == 5
    assert all(0 <= v <= 1 + 1e-6 for v in rep["opt_vs_sar"]["a_s0"])
