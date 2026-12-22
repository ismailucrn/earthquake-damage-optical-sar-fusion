"""How processed is the BRIGHT SAR we receive? Value range and speckle statistics on training tiles.

    python scripts/sar_data_check.py --cache-dir /path/cache --tiles 40 --out results/sar_data_check.json

For multiplicative speckle the coefficient of variation CV = std/mean is constant in homogeneous areas:
about 0.52 for single-look amplitude, 1.0 for single-look intensity, lower after multilooking or filtering,
and much lower on a dB (log) scale. We report CV over 8x8 windows (lowest-decile median = homogeneous areas)
and the fraction of saturated / zero pixels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.data.bright import load_cached, read_split
from gated_fusion.utils import write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--tiles", type=int, default=40)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids = read_split(Path(args.splits_dir) / "train.txt")
    ids = ids[:: max(1, len(ids) // args.tiles)][: args.tiles]
    vals, cvs, cvs_log, low_cv = [], [], [], []
    for tid in ids:
        a = np.asarray(load_cached(args.cache_dir, tid)["post"])[0].astype(np.float64)
        vals.append(a[::4, ::4].ravel())
        k = args.window
        h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
        blk = a[:h, :w].reshape(h // k, k, w // k, k).transpose(0, 2, 1, 3).reshape(-1, k * k)
        m, s = blk.mean(1), blk.std(1)
        ok = m > 5
        cv = s[ok] / m[ok]
        lg = np.log(blk[ok] + 1).std(1)
        cvs.append(cv)
        cvs_log.append(lg)
        low_cv.append(float(np.median(np.sort(cv)[: max(1, len(cv) // 10)])))
    v = np.concatenate(vals)
    cv, lg = np.concatenate(cvs), np.concatenate(cvs_log)
    out = {
        "tiles": len(ids), "dtype": "uint8",
        "fraction_zero": float((v == 0).mean()), "fraction_255": float((v == 255).mean()),
        "percentiles": {str(p): float(np.percentile(v, p)) for p in (1, 5, 25, 50, 75, 95, 99)},
        "mean": float(v.mean()),
        "cv_median": float(np.median(cv)),
        "cv_lowest_decile_median": float(np.median(np.sort(cv)[: len(cv) // 10])),
        "cv_lowest_decile_median_per_tile": float(np.median(low_cv)),
        "log_std_lowest_decile_median": float(np.median(np.sort(lg)[: len(lg) // 10])),
        "reference_cv": {"single_look_amplitude": 0.523, "single_look_intensity": 1.0},
    }
    write_json(args.out, out)
    print(out)


if __name__ == "__main__":
    main()
