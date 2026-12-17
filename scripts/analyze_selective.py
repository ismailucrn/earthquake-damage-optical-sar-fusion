"""Calibration + abstention analysis from the per-building grid outputs.

    python scripts/analyze_selective.py --run results/gated_s0                 # fit and report on val
    python scripts/analyze_selective.py --run results/gated_s0 --eval-split test   # T from val, report on test

Temperature is always fitted on the CLEAN **val** buildings and applied unchanged to
every condition of the evaluation split. Writes <run>/selective_<eval-split>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.calibration import apply_temperature, classwise_ece, ece, fit_temperature
from gated_fusion.selective import summarize
from gated_fusion.utils import write_json


def load_grid(run: Path, split: str) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(run / f"grid_{split}_buildings.npz")
    out: dict[str, dict[str, np.ndarray]] = {}
    for key in z.files:
        if "__" not in key:
            continue
        cond, field = key.split("__", 1)
        out.setdefault(cond, {})[field] = z[key]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    run = Path(args.run)

    val = load_grid(run, "val")
    t = fit_temperature(val["clean"]["mean_probs"], val["clean"]["gt"])
    grid = val if args.eval_split == "val" else load_grid(run, args.eval_split)
    res = {"temperature": t, "fitted_on": "val/clean", "conditions": {}}
    for cond, b in grid.items():
        p_raw, y = b["mean_probs"], b["gt"]
        p_cal = apply_temperature(p_raw, t)
        res["conditions"][cond] = {
            "ECE_raw": ece(p_raw, y), "ECE_cal": ece(p_cal, y),
            "classwise_ECE_cal": classwise_ece(p_cal, y),
            **summarize(p_cal, y),
        }
    write_json(run / f"selective_{args.eval_split}.json", res)
    c = res["conditions"].get("clean", {})
    print(json.dumps({"T": round(t, 3), "clean_ECE_raw": c.get("ECE_raw"), "clean_ECE_cal": c.get("ECE_cal"),
                      "clean_AURC_destroyed": c.get("AURC_destroyed")}, indent=2))


if __name__ == "__main__":
    main()
