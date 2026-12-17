"""End-to-end smoke test: synthetic tiles -> cache -> train -> resume -> evaluate."""
import json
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
