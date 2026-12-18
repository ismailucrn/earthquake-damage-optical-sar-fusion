"""Small runnable example: the whole pipeline on synthetic tiles, on CPU, in a few minutes.

    python scripts/small_example.py                # train -> grid -> calibration -> error analysis
    python scripts/small_example.py --demo         # ... then open the Gradio demo on the synthetic tiles

Uses the full model's config (configs/final/gated.yaml) with a tiny budget and no pretrained weights,
so the numbers are meaningless; it shows that every step runs and what each one writes.
Output: small_example/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import _path  # noqa: F401
from gated_fusion.synthetic import make_synthetic_dataset

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["clean", "sar_shift_8", "sar_speckle_L1", "optical_swap", "sar_missing"]


def run(*args) -> None:
    print("$", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "small_example"))
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    d = make_synthetic_dataset(out / "data", n=(8, 3, 3), size=128)
    cache, run_dir = out / "data/cache", out / "run_gated"
    run(ROOT / "scripts/prepare_cache.py", "--raw", d["raw"], "--cache", cache, "--splits", d["splits"])
    run(ROOT / "scripts/train.py", "--config", ROOT / "configs/final/gated.yaml", "--run-dir", run_dir, "--set",
        f"data.cache_dir={cache}", f"data.splits_dir={d['splits']}", "device=cpu", "model.encoder_weights=null",
        f"train.iters={args.iters}", "train.batch_size=2", "train.crop_size=64", "train.workers=0",
        "train.amp=false", f"train.eval_every={args.iters}", "train.log_every=10", "eval.batch_size=1")
    for split in ("val", "test"):
        run(ROOT / "scripts/evaluate_grid.py", "--run", run_dir, "--split", split, "--device", "cpu", "--only", *CONDS)
    run(ROOT / "scripts/analyze_selective.py", "--run", run_dir, "--eval-split", "test")
    run(ROOT / "scripts/error_analysis.py", "--run", run_dir, "--split", "test", "--device", "cpu",
        "--conditions", *CONDS)
    grid = json.loads((run_dir / "grid_test.json").read_text())
    print("\nwritten to", run_dir)
    for cond, r in grid.items():
        print(f"  {cond:16s} mIoU {r['pixel']['mIoU']:.3f}  w_opt {r.get('gate', {}).get('w_opt_mean', float('nan')):.2f}")
    if args.demo:
        run(ROOT / "app/demo.py", "--run", run_dir, "--tiles", cache, "--cache-dir", cache, "--device", "cpu")


if __name__ == "__main__":
    main()
