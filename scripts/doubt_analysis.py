"""Learned abstention ("doubt") vs the top-probability rule, from the per-building grid outputs (CPU only).

    python scripts/doubt_analysis.py --run results/final_gated_s0

Needs <run>/grid_val_buildings.npz and grid_test_buildings.npz (scripts/evaluate_grid.py). Temperature,
the doubt model and both acceptance thresholds (80 % coverage) are fitted on **val** only; test is
evaluated once. Writes <run>/doubt_test.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from analyze_selective import load_grid
from gated_fusion.calibration import apply_temperature, fit_temperature
from gated_fusion.doubt import DoubtModel, class_weights, features
from gated_fusion.selective import aurc, missed_capture, threshold_for_coverage
from gated_fusion.utils import write_json

DESTROYED, INTACT = 2, 0


def _x(b: dict, t: float) -> tuple[np.ndarray, np.ndarray]:
    p = apply_temperature(b["mean_probs"], t)
    return p, features(p, b["signals"], b["w_opt"], b["area"])


def evaluate_rule(conf: np.ndarray, thr: float, p: np.ndarray, y: np.ndarray, n_flag: int | None = None) -> dict:
    """Accepted = conf >= thr, or, with ``n_flag``, all but the n_flag least confident (matched coverage)."""
    pred = p.argmax(1)
    if n_flag is None:
        accept = conf >= thr
    else:
        accept = np.ones(len(conf), bool)
        accept[np.argsort(conf, kind="stable")[:n_flag]] = False
    correct = (pred == y).astype(float)
    w_d = (y == DESTROYED).astype(float)
    return {
        "coverage": float(accept.mean()),
        "missed_destroyed": int(((y == DESTROYED) & (pred == INTACT) & accept).sum()),
        "missed_damaged_or_destroyed": int(((y > 0) & (pred == INTACT) & accept).sum()),
        "accuracy_accepted": float(correct[accept].mean()) if accept.any() else float("nan"),
        "AURC_destroyed": aurc(conf, correct, w_d) if w_d.sum() else float("nan"),
        "caught@20": missed_capture(conf, correct, w_d, 0.2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--l2", type=float, default=1.0)
    args = ap.parse_args()
    run = Path(args.run)
    val, test = load_grid(run, "val"), load_grid(run, "test")
    t = fit_temperature(val["clean"]["mean_probs"], val["clean"]["gt"])

    xs, errs, ys = [], [], []
    for b in val.values():  # all conditions pooled: the corruptions are what the signals are for
        p, x = _x(b, t)
        xs.append(x), errs.append((p.argmax(1) != b["gt"]).astype(float)), ys.append(b["gt"])
    x_val, y_val = np.concatenate(xs), np.concatenate(ys)
    model = DoubtModel(l2=args.l2).fit(x_val, np.concatenate(errs), class_weights(y_val))

    p_vc, x_vc = _x(val["clean"], t)
    thr_max = threshold_for_coverage(p_vc.max(1), args.coverage)
    thr_doubt = threshold_for_coverage(model.confidence(x_vc), args.coverage)

    out = {"temperature": t, "coverage_target": args.coverage, "fitted_on": "val (all conditions)",
           "thresholds": {"max_prob": thr_max, "doubt": thr_doubt}, "model": model.to_dict(), "conditions": {}}
    for cond, b in test.items():
        p, x = _x(b, t)
        y = b["gt"]
        base = evaluate_rule(p.max(1), thr_max, p, y)
        n_flag = int(round((1 - base["coverage"]) * len(y)))
        out["conditions"][cond] = {
            "max_prob": base,
            "doubt": evaluate_rule(model.confidence(x), thr_doubt, p, y),
            "doubt_matched": evaluate_rule(model.confidence(x), 0.0, p, y, n_flag=n_flag),
        }
    conds = out["conditions"]
    out["summary"] = {
        rule: {"missed_destroyed_sum": int(sum(c[rule]["missed_destroyed"] for c in conds.values())),
               "mean_coverage": float(np.mean([c[rule]["coverage"] for c in conds.values()])),
               "mean_AURC_destroyed": float(np.nanmean([c[rule]["AURC_destroyed"] for c in conds.values()])),
               "mean_caught@20": float(np.nanmean([c[rule]["caught@20"] for c in conds.values()]))}
        for rule in ("max_prob", "doubt", "doubt_matched")}
    write_json(run / "doubt_test.json", out)
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
