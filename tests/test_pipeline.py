"""End-to-end smoke test: synthetic tiles -> cache -> train -> resume -> evaluate."""
import json

import numpy as np
import subprocess
import sys

from conftest import ROOT


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True, cwd=ROOT)


def test_train_resume_evaluate(synthetic_data, tmp_path):
    run = tmp_path / "run"
    common = ["--config", ROOT / "configs/smoke.yaml", "--run-dir", run, "--set",
              f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
              "train.crop_size=32"]
    _run(ROOT / "scripts/train.py", *common, "train.iters=10")
    assert (run / "last.pt").exists() and (run / "best.pt").exists()
    out = _run(ROOT / "scripts/train.py", *common, "train.iters=14")
    assert "resumed from iter 10" in out.stdout
    summary = json.loads((run / "train_summary.json").read_text())
    assert summary["iters"] == 14
    _run(ROOT / "scripts/evaluate.py", "--run", run, "--split", "test", "--device", "cpu")
    m = json.loads((run / "metrics_test.json").read_text())
    assert 0 <= m["pixel"]["mIoU"] <= 1 and m["building"]["n_buildings"] > 0
    assert (run / "buildings_test.npz").exists()


def test_gated_with_augmentation_and_grid(synthetic_data, tmp_path):
    run = tmp_path / "gated"
    _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/gated_v2.yaml", "--run-dir", run, "--set",
         f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
         "device=cpu", "model.encoder_weights=null", "train.iters=4", "train.batch_size=2", "train.crop_size=32",
         "train.workers=0", "train.amp=false", "train.eval_every=4", "train.log_every=2", "eval.batch_size=1")
    _run(ROOT / "scripts/evaluate_grid.py", "--run", run, "--split", "val", "--device", "cpu",
         "--only", "clean", "sar_shift_8", "optical_swap", "sar_missing")
    grid = json.loads((run / "grid_val.json").read_text())
    assert set(grid) == {"clean", "sar_shift_8", "optical_swap", "sar_missing"}
    for res in grid.values():
        assert 0 <= res["pixel"]["mIoU"] <= 1
        assert abs(res["gate"]["w_opt_mean"] + res["gate"]["w_sar_mean"] - 1) < 1e-5


def test_run_queue_trains_and_grids(synthetic_data, tmp_path):
    res = tmp_path / "res"
    _run(ROOT / "scripts/run_queue.py", "--configs", "smoke", "--grid-split", "val", "test", "--cache", synthetic_data["cache"],
         "--results", res, "--workers", "0", "--extra", f"data.splits_dir={synthetic_data['splits']}",
         "train.iters=2", "train.crop_size=32")
    assert (res / "smoke_s0" / "grid_val.json").exists()
    assert (res / "smoke_s0" / "selective_test.json").exists()
    sel = json.loads((res / "smoke_s0" / "selective_val.json").read_text())
    assert sel["temperature"] > 0 and "clean" in sel["conditions"]
    (res / "smoke_s0").rename(res / "baseline_s0")
    out = tmp_path / "tables.md"
    _run(ROOT / "scripts/make_tables.py", "--results", res, "--out", out)
    assert "Early fusion (I9)" in out.read_text()


def test_benchmark_runs_on_cpu(tmp_path):
    out = tmp_path / "bench.json"
    _run(ROOT / "scripts/benchmark.py", "--configs", "baseline", "gated_v2", "--size", "64", "--reps", "2",
         "--warmup", "1", "--device", "cpu", "--out", out)
    rows = json.loads(out.read_text())
    assert rows[0]["ms_per_tile"] > 0 and 0 < rows[1]["gate_share"] < 5


def test_error_analysis_runs(synthetic_data, tmp_path):
    run = tmp_path / "gated"
    _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/gated_v2.yaml", "--run-dir", run, "--set",
         f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
         "device=cpu", "model.encoder_weights=null", "train.iters=2", "train.batch_size=2", "train.crop_size=32",
         "train.workers=0", "train.amp=false", "train.eval_every=2", "train.log_every=1", "eval.batch_size=1")
    _run(ROOT / "scripts/error_analysis.py", "--run", run, "--split", "test", "--device", "cpu",
         "--conditions", "clean", "sar_missing")
    res = json.loads((run / "error_analysis_test.json").read_text())
    assert set(res["conditions"]) == {"clean", "sar_missing"}
    miss = res["conditions"]["sar_missing"]
    if sum(miss["errors"]["abstained"].values()):
        assert miss["reasons_abstained"]["sar_missing"] == sum(miss["reasons_abstained"].values())
    assert (run / "error_buildings_test.npz").exists()


def test_make_figures_from_committed_results(tmp_path):
    import pytest

    pytest.importorskip("matplotlib")
    _run(ROOT / "scripts/make_figures.py", "--results", ROOT / "results", "--split", "val", "--out", tmp_path)
    assert (tmp_path / "robustness_val.png").exists() and (tmp_path / "gate_weights_val.png").exists()


def test_build_report_renders_without_placeholders(tmp_path):
    import pytest

    if not (ROOT / "results/final_gated_s0/grid_test.json").exists():
        pytest.skip("final results not present")
    _run(ROOT / "scripts/build_report.py", "--build-dir", tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert "{{" not in text and "| Model |" in text


def test_training_with_building_loss(synthetic_data, tmp_path):
    run = tmp_path / "bld"
    out = _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/gated_v2.yaml", "--run-dir", run, "--set",
               f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
               "device=cpu", "model.encoder_weights=null", "train.iters=3", "train.batch_size=2", "train.crop_size=32",
               "train.workers=0", "train.amp=false", "train.eval_every=3", "train.log_every=1", "eval.batch_size=1",
               "train.building_loss_weight=0.5")
    assert (run / "best.pt").exists()
    losses = [json.loads(line)["loss"] for line in (run / "log.jsonl").read_text().splitlines() if '"loss"' in line]
    assert losses and all(np.isfinite(losses))


def test_sar_features_cross_modal_train_and_grid(synthetic_data, tmp_path):
    run = tmp_path / "gated_sar_xm"
    _run(ROOT / "scripts/train.py", "--config", ROOT / "configs/final/gated_sar_xm.yaml", "--run-dir", run, "--set",
         f"data.cache_dir={synthetic_data['cache']}", f"data.splits_dir={synthetic_data['splits']}",
         "device=cpu", "model.encoder_weights=null", "train.iters=4", "train.batch_size=2", "train.crop_size=64",
         "train.workers=0", "train.amp=false", "train.eval_every=4", "train.log_every=2", "eval.batch_size=1")
    _run(ROOT / "scripts/evaluate_grid.py", "--run", run, "--split", "val", "--device", "cpu",
         "--only", "clean", "sar_speckle_L1", "sar_missing")
    grid = json.loads((run / "grid_val.json").read_text())
    assert set(grid) == {"clean", "sar_speckle_L1", "sar_missing"}
    assert all(0 <= r["pixel"]["mIoU"] <= 1 for r in grid.values())
    _run(ROOT / "scripts/cross_modal_consistency.py", "--run", run, "--split", "val", "--device", "cpu", "--max-tiles", "2")
    cm = json.loads((run / "cross_modal_val.json").read_text())
    assert set(cm) == {"clean", "sar_missing", "sar_speckle_L1"}


def test_sar_data_check(synthetic_data, tmp_path):
    out = tmp_path / "sar.json"
    _run(ROOT / "scripts/sar_data_check.py", "--cache-dir", synthetic_data["cache"], "--splits-dir",
         synthetic_data["splits"], "--tiles", "3", "--out", out)
    assert "cv_lowest_decile_median" in json.loads(out.read_text())
