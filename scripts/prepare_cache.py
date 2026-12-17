"""Convert raw BRIGHT GeoTIFFs into one compressed .npz per tile + SAR stats.

    python scripts/prepare_cache.py --raw data/raw --cache data/cache

Writes:
    <cache>/<tile_id>.npz     pre (3,H,W) uint8, post (1,H,W), label (H,W) uint8
    <cache>/sar_stats.json    SAR normalisation from the TRAIN split only
    <cache>/data_report.json  dtypes, shapes, pixel and building counts per split
The cache folder is what gets uploaded to Kaggle as a dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.data.bright import read_split
from gated_fusion.data.io import load_cached, load_raw_tile, raw_paths, save_cached
from gated_fusion.metrics import building_instances


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--sar-log", choices=["auto", "yes", "no"], default="auto",
                    help="log1p the SAR before normalising; auto = only if not uint8")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    report: dict = {"splits": {}}
    sar_dtype = None
    for split in ("train", "val", "test"):
        ids = read_split(Path(args.splits) / f"{split}.txt")
        missing = [t for t in ids if not all(p.exists() for p in raw_paths(args.raw, t).values())]
        if missing:
            print(f"{split}: {len(missing)} tiles missing raw files, e.g. {missing[:3]}")
        pix = np.zeros(4, np.int64)
        bld = np.zeros(3, np.int64)
        done = 0
        for i, tid in enumerate(ids):
            if tid in missing:
                continue
            out = cache / f"{tid}.npz"
            if out.exists() and not args.overwrite:
                t = load_cached(cache, tid)
            else:
                t = load_raw_tile(args.raw, tid)
                save_cached(cache, tid, t)
            if sar_dtype is None:
                sar_dtype = str(t["post"].dtype)
                report["example"] = {k: [list(v.shape), str(v.dtype)] for k, v in t.items()}
            pix += np.bincount(t["label"].reshape(-1), minlength=4)[:4]
            _, cls = building_instances(t["label"])
            bld += np.bincount(cls, minlength=4)[1:4]
            done += 1
            if (i + 1) % 100 == 0:
                print(f"  {split}: {i + 1}/{len(ids)}", flush=True)
        report["splits"][split] = {
            "tiles": done, "missing": len(missing),
            "pixels": dict(zip(["background", "intact", "damaged", "destroyed"], pix.tolist())),
            "buildings": dict(zip(["intact", "damaged", "destroyed"], bld.tolist())),
        }
        print(split, json.dumps(report["splits"][split]))

    use_log = args.sar_log == "yes" or (args.sar_log == "auto" and sar_dtype != "uint8")
    # running mean/var over train tiles (subsampled pixels keep it fast)
    rng = np.random.default_rng(0)
    vals = []
    for tid in read_split(Path(args.splits) / "train.txt"):
        f = cache / f"{tid}.npz"
        if not f.exists():
            continue
        x = load_cached(cache, tid)["post"].astype(np.float32).reshape(-1)
        x = np.log1p(np.maximum(x, 0)) if use_log else x
        vals.append(rng.choice(x, size=min(20000, x.size), replace=False))
    allv = np.concatenate(vals)
    stats = {"log": bool(use_log), "mean": float(allv.mean()), "std": float(allv.std()),
             "p1": float(np.percentile(allv, 1)), "p99": float(np.percentile(allv, 99)),
             "source_dtype": sar_dtype, "n_train_tiles": len(vals)}
    (cache / "sar_stats.json").write_text(json.dumps(stats, indent=2))
    report["sar_stats"] = stats
    (cache / "data_report.json").write_text(json.dumps(report, indent=2))
    print("sar_stats", json.dumps(stats))


if __name__ == "__main__":
    main()
