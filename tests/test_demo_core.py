import numpy as np

from conftest import ROOT
from gated_fusion.data.io import load_cached
from gated_fusion.demo_core import (DamageAssessor, building_reason, optical_to_rgb, render_buildings, sar_to_rgb,
                                    tile_summary)
from test_pipeline import _run


def test_assessor_on_synthetic_tile(synthetic_data, tmp_path):
    run = tmp_path / "gated"
    _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/gated_v2.yaml", "--run-dir", run, "--set",
         f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
         "device=cpu", "model.encoder_weights=null", "train.iters=1", "train.batch_size=2", "train.crop_size=32",
         "train.workers=0", "train.amp=false", "train.eval_every=1", "train.log_every=1", "eval.batch_size=1")
    a = DamageAssessor(run, device="cpu")
    assert a.calibration_source == "defaults"
    tid = synthetic_data["ids"]["test"][0]
    tile = load_cached(synthetic_data["cache"], tid)
    for kind, sev in [("clean", 0), ("sar_missing", 1), ("optical_swap", 1)]:
        res = a.assess(tile, kind, sev)
        n = len(res["gt"])
        assert n > 0 and res["pred"].shape == (n,) and res["abstain"].dtype == bool
        assert 0 <= res["w_opt"] <= 1
    miss = a.assess(tile, "sar_missing", 1)
    assert miss["reason"] == "sar_missing"
    opt, sar = optical_to_rgb(miss["optical_view"]), sar_to_rgb(miss["sar_view"])
    img = render_buildings(opt, tile["label"], miss["pred"], miss["abstain"])
    assert img.shape == opt.shape == sar.shape and img.dtype == np.uint8
    rows = a.building_rows(miss, only_abstained=False)
    assert len(rows) == min(len(miss["pred"]), 60)
    assert all(r[5].startswith("SAR missing; torn between") for r in rows if r[4] == "send a team")
    s = tile_summary(miss)
    assert s["intact"] + s["damaged"] + s["destroyed"] + s["team"] == s["n"]
    assert s["destroyed_found"] + s["destroyed_team"] + s["destroyed_as_damaged"] + s["destroyed_missed"] \
        == s["destroyed_true"]


def test_demo_runner_and_ui(synthetic_data, tmp_path):
    import importlib.util

    import pytest

    run = tmp_path / "base"
    _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/smoke.yaml", "--run-dir", run, "--set",
         f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
         "train.iters=1", "train.crop_size=32")
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "app/demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    a = DamageAssessor(run, device="cpu")
    runner = demo.make_runner(a, synthetic_data["cache"])
    tid = synthetic_data["ids"]["val"][0]
    for name in demo.CORRUPTIONS:
        head, truth, clean_map, pred, gate, rows, opt, sar, blocks = runner(tid, name)
        assert opt.shape == pred.shape == clean_map.shape and "buildings" in head
        assert all(len(r) == 6 for r in rows)
    assert "Model without a gate" in gate
    pytest.importorskip("gradio")
    assert demo.build_ui(a, synthetic_data["cache"]) is not None


def test_building_reason():
    p = np.array([0.5, 0.1, 0.4])
    assert building_reason(p, "model_uncertain") == "torn between intact (0.50) and destroyed (0.40)"
    assert building_reason(p, "high_speckle").startswith("High SAR speckle; torn between intact")
