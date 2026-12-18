"""Error analysis (I14) + abstention reasons + block priority for one trained run.

    python scripts/error_analysis.py --run results/final_gated_s0 --split test

Steps (val is used for every choice, the evaluation split only for reporting):
1. Evaluate clean val -> temperature T, abstention threshold for ``--coverage`` and the
   reason thresholds from the clean tiles' quality signals.
2. Evaluate the chosen conditions on ``--split`` with the same corruption seed as the grid.
3. Per condition: error categories (accepted vs sent to the field team), reason labels of
   the abstained buildings and how often the reason matches the known corruption, and the
   destroyed-building share found in the top-ranked blocks.

Writes <run>/error_analysis_<split>.json and <run>/error_buildings_<split>.npz (for figures).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.calibration import apply_temperature, fit_temperature
from gated_fusion.corruptions import SarScale, corruption_grid
from gated_fusion.data.bright import load_sar_stats
from gated_fusion.engine import evaluate, load_for_eval, make_dataset, make_loader, sar_stats_path
from gated_fusion.selective import threshold_for_coverage
from gated_fusion.triage import (CATEGORIES, EXPECTED_REASON, REASONS, abstention_reasons, block_priority,
                                 destroyed_recall_at_blocks, error_categories, error_table,
                                 fit_reason_thresholds, reason_counts)
from gated_fusion.utils import write_json

GRID_SEED = 2023  # same as evaluate_grid.py
DEFAULT_CONDITIONS = ["clean", "sar_shift_8", "sar_speckle_L1", "optical_missing", "optical_swap", "sar_missing"]


def analyse(b: dict, t: float, thr_conf: float, thr_reason: dict, kind: str, block_px: int) -> dict:
    p = apply_temperature(b["mean_probs"], t)
    pred = p.argmax(1)
    abstain = p.max(1) < thr_conf
    reasons = abstention_reasons(b["signals"], thr_reason)
    expected = EXPECTED_REASON.get(kind)
    agree = float((reasons[abstain] == REASONS.index(expected)).mean()) if abstain.any() and expected else float("nan")
    rows = block_priority(b["tile"], b["cy"], b["cx"], p[:, 2], b["area"], block_px, gt=b["gt"])
    return {
        "n_buildings": int(len(pred)),
        "coverage": float(1 - abstain.mean()),
        "accuracy_accepted": float((pred[~abstain] == b["gt"][~abstain]).mean()) if (~abstain).any() else float("nan"),
        "errors": error_table(b["gt"], pred, abstain),
        "reasons_abstained": reason_counts(reasons, abstain),
        "expected_reason": expected,
        "reason_agreement": agree,
        "w_opt_mean": float(np.nanmean(b["w_opt"])) if np.isfinite(b["w_opt"]).any() else None,
        "blocks": {"n_blocks": len(rows), **destroyed_recall_at_blocks(rows), "top10": rows[:10]},
        "_arrays": {"pred": pred, "abstain": abstain, "reason": reasons, "category": error_categories(b["gt"], pred),
                    "p_destroyed": p[:, 2]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS)
    ap.add_argument("--coverage", type=float, default=0.8, help="target coverage on clean val")
    ap.add_argument("--reason-q", type=float, default=0.05)
    ap.add_argument("--block-px", type=int, default=256)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--cache-dir")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    run = Path(args.run)

    model, cfg, dev = load_for_eval(run, args.ckpt, args.device, args.cache_dir)
    scale = SarScale.from_stats(load_sar_stats(sar_stats_path(cfg)))
    workers = cfg["train"].get("workers", 2)
    amp = cfg["train"].get("amp", True)

    def run_eval(split: str, cond: dict) -> dict:
        ds = make_dataset(cfg, split, train=False)
        dl = make_loader(ds, cfg["eval"]["batch_size"], False, workers, cfg["seed"])
        return evaluate(model, dl, dev, cfg["task"], amp=amp, keep_buildings=True, corruption=cond,
                        sar_scale=scale, seed=GRID_SEED)["_buildings"]

    grid = {c["name"]: c for c in corruption_grid()}
    val = run_eval("val", grid["clean"])
    t = fit_temperature(val["mean_probs"], val["gt"])
    thr_conf = threshold_for_coverage(apply_temperature(val["mean_probs"], t).max(1), args.coverage)
    _, first = np.unique(val["tile"], return_index=True)  # one signal row per tile
    thr_reason = fit_reason_thresholds(val["signals"][first], args.reason_q)

    out = {"temperature": t, "confidence_threshold": thr_conf, "target_coverage": args.coverage,
           "reason_thresholds": thr_reason, "categories": list(CATEGORIES), "reasons": list(REASONS),
           "fitted_on": "val/clean", "split": args.split, "conditions": {}}
    arrays = {}
    for name in args.conditions:
        b = val if (args.split == "val" and name == "clean") else run_eval(args.split, grid[name])
        res = analyse(b, t, thr_conf, thr_reason, grid[name]["kind"], args.block_px)
        arr = res.pop("_arrays")
        arrays.setdefault("tile", b["tile"])
        for k in ("gt", "area", "cy", "cx"):
            arrays.setdefault(k, b[k])
        arrays.update({f"{name}__{k}": v for k, v in arr.items()})
        out["conditions"][name] = res
        print(json.dumps({"cond": name, "coverage": round(res["coverage"], 3),
                          "reason_agreement": res["reason_agreement"],
                          **{k: v for k, v in res["blocks"].items() if k.startswith("destroyed_in")}}), flush=True)
    write_json(run / f"error_analysis_{args.split}.json", out)
    np.savez_compressed(run / f"error_buildings_{args.split}.npz", **arrays)


if __name__ == "__main__":
    main()
