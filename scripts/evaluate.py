"""Evaluate a trained run on a split (clean inputs).

    python scripts/evaluate.py --run results/baseline_s0 --split val
    python scripts/evaluate.py --run results/baseline_s0 --split test   # final numbers only

Writes <run>/metrics_<split>.json and <run>/buildings_<split>.npz (per-building
probabilities, used later for calibration and abstention).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.engine import evaluate, load_for_eval, make_dataset, make_loader
from gated_fusion.utils import deep_update, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--cache-dir", help="override data.cache_dir (e.g. on another machine)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, cfg, dev = load_for_eval(args.run, args.ckpt, args.device)
    if args.cache_dir:
        cfg = deep_update(cfg, {"data": {"cache_dir": args.cache_dir, "sar_stats": None}})
    ds = make_dataset(cfg, args.split, train=False)
    dl = make_loader(ds, cfg["eval"]["batch_size"], False, cfg["train"].get("workers", 2), cfg["seed"])
    res = evaluate(model, dl, dev, cfg["task"], amp=cfg["train"].get("amp", True), keep_buildings=True)
    b = res.pop("_buildings")
    np.savez_compressed(Path(args.run) / f"buildings_{args.split}.npz", **b)
    write_json(Path(args.run) / f"metrics_{args.split}.json", res)
    print(json.dumps({"split": args.split, "pixel_mIoU": res["pixel"]["mIoU"],
                      "pixel_IoU": res["pixel"]["IoU"], "building_macro_F1": res["building"]["macro_F1"]}, indent=2))


if __name__ == "__main__":
    main()
