"""Train a list of configs one after another on one GPU, then run the corruption grid on val.

    CUDA_VISIBLE_DEVICES=0 python scripts/run_queue.py --configs gated two_branch_aug --cache /path/cache

Used by the Kaggle notebooks to keep both T4s busy (one queue per GPU). Each run
resumes from last.pt, so re-running the same queue after an interruption is safe.
A failed run is logged and the queue moves on.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True, help="config names in configs/ (no .yaml)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--grid-split", default="val", help="'none' to skip the corruption grid")
    ap.add_argument("--extra", nargs="*", default=[], help="extra --set overrides for training")
    args = ap.parse_args()

    py = sys.executable
    for name in args.configs:
        t0 = time.time()
        run_dir = Path(args.results) / f"{name}_s{args.seed}"
        rc = run([py, "scripts/train.py", "--config", f"configs/{name}.yaml", "--run-dir", str(run_dir), "--set",
                  f"seed={args.seed}", f"data.cache_dir={args.cache}", f"train.workers={args.workers}", *args.extra])
        if rc != 0:
            print(f"!! training {name} failed with code {rc}", flush=True)
            continue
        if args.grid_split != "none":
            run([py, "scripts/evaluate_grid.py", "--run", str(run_dir), "--split", args.grid_split,
                 "--cache-dir", args.cache])
        print(f"== {name} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
