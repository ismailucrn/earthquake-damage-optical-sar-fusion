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
    ap.add_argument("--configs", nargs="+", required=True,
                    help="config names under configs/ without .yaml, optionally with @seed (e.g. final/gated@1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--grid-split", nargs="+", default=["val"], help="splits for the corruption grid; 'none' to skip")
    ap.add_argument("--extra", nargs="*", default=[], help="extra --set overrides for training")
    args = ap.parse_args()

    py = sys.executable
    for item in args.configs:
        name, _, s = item.partition("@")
        seed = int(s) if s else args.seed
        t0 = time.time()
        run_dir = Path(args.results) / f"{name.replace('/', '_')}_s{seed}"
        rc = run([py, "scripts/train.py", "--config", f"configs/{name}.yaml", "--run-dir", str(run_dir), "--set",
                  f"seed={seed}", f"data.cache_dir={args.cache}", f"train.workers={args.workers}", *args.extra])
        if rc != 0:
            print(f"!! training {name} failed with code {rc}", flush=True)
            continue
        for split in args.grid_split:
            if split == "none":
                break
            run([py, "scripts/evaluate_grid.py", "--run", str(run_dir), "--split", split, "--cache-dir", args.cache])
        if "val" in args.grid_split:
            for split in args.grid_split:  # temperature is always fitted on val
                run([py, "scripts/analyze_selective.py", "--run", str(run_dir), "--eval-split", split])
        print(f"== {item} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
