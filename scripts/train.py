"""Train one model from a YAML config.

    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/baseline.yaml --set seed=1 train.iters=200 data.limit=16

The run folder defaults to results/<config name>_s<seed>/. Re-running the same
command resumes from last.pt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _path  # noqa: F401
from gated_fusion.engine import train
from gated_fusion.utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.iters=100")
    ap.add_argument("--run-dir")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    run_dir = args.run_dir or Path(cfg.get("results_dir", "results")) / f"{Path(args.config).stem}_s{cfg['seed']}"
    summary = train(cfg, run_dir)
    print(f"done: best val mIoU {summary['best_val_mIoU']:.4f} at iter {summary['best_iter']} -> {run_dir}")


if __name__ == "__main__":
    main()
