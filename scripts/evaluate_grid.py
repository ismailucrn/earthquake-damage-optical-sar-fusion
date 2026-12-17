"""Evaluate a run under every test-time corruption of the grid (I12).

    python scripts/evaluate_grid.py --run results/gated_s0 --split val
    python scripts/evaluate_grid.py --run results/gated_s0 --split test --only clean sar_missing

Writes <run>/grid_<split>.json (per condition: pixel mIoU/IoU, building F1, mean gate
weights) and <run>/grid_<split>_buildings.npz (per-building probabilities per condition,
for calibration and abstention). The corruption seed is fixed, so every model sees the
same corrupted inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.corruptions import SarScale, corruption_grid
from gated_fusion.data.bright import load_sar_stats
from gated_fusion.engine import evaluate, load_for_eval, make_dataset, make_loader, sar_stats_path
from gated_fusion.utils import write_json

GRID_SEED = 2023


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--cache-dir")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", nargs="*", help="condition names to run (default: all)")
    args = ap.parse_args()

    model, cfg, dev = load_for_eval(args.run, args.ckpt, args.device, args.cache_dir)
    scale = SarScale.from_stats(load_sar_stats(sar_stats_path(cfg)))
    ds = make_dataset(cfg, args.split, train=False)
    dl = make_loader(ds, cfg["eval"]["batch_size"], False, cfg["train"].get("workers", 2), cfg["seed"])
    results, arrays = {}, {}
    for cond in corruption_grid():
        if args.only and cond["name"] not in args.only:
            continue
        res = evaluate(model, dl, dev, cfg["task"], amp=cfg["train"].get("amp", True), keep_buildings=True,
                       corruption=cond, sar_scale=scale, seed=GRID_SEED)
        b = res.pop("_buildings")
        arrays.setdefault("tile", b.pop("tile"))  # same building order in every condition
        arrays.update({f"{cond['name']}__{k}": v for k, v in b.items()})
        results[cond["name"]] = {"kind": cond["kind"], "severity": cond["severity"], **res}
        line = {"cond": cond["name"], "mIoU": round(res["pixel"]["mIoU"], 4),
                "bF1": round(res["building"]["macro_F1"], 4), **res.get("gate", {})}
        print(json.dumps(line), flush=True)
    write_json(Path(args.run) / f"grid_{args.split}.json", results)
    np.savez_compressed(Path(args.run) / f"grid_{args.split}_buildings.npz", **arrays)


if __name__ == "__main__":
    main()
