"""Build the report tables from results/*/ JSON files (no number is typed by hand).

    python scripts/make_tables.py --split val --out docs/report/tables_val.md

Reads per run: train_summary.json, grid_<split>.json, selective_<split>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FINAL_ORDER = ["baseline", "sar_only", "optical_only", "two_branch", "gated_noaug", "baseline_aug", "two_branch_aug_r34",
               "gated_nosup", "gated_r34", "two_branch_aug", "gated"]
# Since 22 Dec the main model uses a SAR-specific encoder (EfficientNet-B2); build_report.py maps
# gated -> final_gated_het_*, two_branch_aug -> final_two_branch_aug_het_*, and the ResNet-34/ResNet-34
# runs to *_r34. The ablation rows that were only run with ResNet-34 for SAR say so.
FINAL_LABEL = {
    "baseline": "Early fusion (I9)", "sar_only": "SAR only", "optical_only": "Optical only",
    "two_branch": "Two-branch, fixed 0.5 (R34 SAR)", "gated_noaug": "Gated, no aug (R34 SAR)",
    "baseline_aug": "Early fusion + aug",
    "two_branch_aug_r34": "Two-branch fixed 0.5 + aug (R34 SAR)", "gated_nosup": "Gated + aug, no gate sup. (R34 SAR)",
    "gated_r34": "Full design, R34 SAR (previous main)",
    "two_branch_aug": "Two-branch fixed 0.5 + aug (EffNet-B2 SAR)",
    "gated": "**Full: gated + aug + gate sup. (EffNet-B2 SAR)**",
}
ORDER = ["baseline", "sar_only", "optical_only", "two_branch", "gated_noaug", "baseline_aug", "two_branch_aug",
         "gated", "baseline_aug_v2", "two_branch_aug_v2", "gated_v2_nosup", "gated_v2"]
LABEL = {
    "baseline": "Early fusion (I9)", "sar_only": "SAR only", "optical_only": "Optical only",
    "two_branch": "Two-branch, fixed 0.5", "gated_noaug": "Gated, no aug", "baseline_aug": "Early fusion + aug (r1)",
    "two_branch_aug": "Two-branch + aug (r1)", "gated": "Gated + aug (r1)", "baseline_aug_v2": "Early fusion + aug (r2)",
    "two_branch_aug_v2": "Two-branch + aug (r2)", "gated_v2_nosup": "Gated + aug (r2)",
    "gated_v2": "Gated + aug + gate supervision (r2)",
}
SHOW_CONDS = ["sar_shift_16", "sar_speckle_L1", "sar_missing", "optical_missing", "optical_swap", "optical_cloud_50"]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _f(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _mean_json(objs: list):
    """Element-wise mean (and std under key '__std') of nested dicts of floats."""
    if isinstance(objs[0], dict):
        return {k: _mean_json([o[k] for o in objs]) for k in objs[0] if all(k in o for o in objs)}
    if isinstance(objs[0], (int, float)) and not isinstance(objs[0], bool):
        return float(np.mean(objs))
    return objs[0]


def collect(results: Path, split: str, seed: int | None, prefix: str = "", order=None) -> dict:
    """One entry per model; with seed=None, metrics are averaged over all seeds found."""
    runs = {}
    for name in order or ORDER:
        pattern = f"{prefix}{name}_s{seed}" if seed is not None else f"{prefix}{name}_s[0-9]*"
        dirs = sorted(d for d in results.glob(pattern) if (d / f"grid_{split}.json").exists())
        if not dirs:
            continue
        grids = [_load(d / f"grid_{split}.json") for d in dirs]
        sels = [s for s in (_load(d / f"selective_{split}.json") for d in dirs) if s]
        sums = [_load(d / "train_summary.json") or {} for d in dirs]
        clean = [g["clean"]["pixel"]["mIoU"] for g in grids]
        corr = [float(np.mean([v["pixel"]["mIoU"] for k, v in g.items() if k != "clean"])) for g in grids]
        runs[name] = {"grid": _mean_json(grids), "selective": _mean_json(sels) if sels else None,
                      "summary": {"params": sums[0].get("params"),
                                  "train_minutes": float(np.mean([x.get("train_minutes", np.nan) for x in sums]))},
                      "n_seeds": len(dirs), "clean_std": float(np.std(clean)), "corr_std": float(np.std(corr))}
    return runs


def _pm(mean, std, n):
    return f"{mean:.3f} ± {std:.3f}" if n > 1 else f"{mean:.3f}"


def table_main(runs: dict) -> list[str]:
    rows = ["| Model | seeds | clean mIoU | intact | damaged | destroyed | building F1 | corrupted mean mIoU | params (M) | train min |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        c = r["grid"]["clean"]
        iou = c["pixel"]["IoU"]
        corrupted = [v["pixel"]["mIoU"] for k, v in r["grid"].items() if k != "clean"]
        params = r["summary"].get("params")
        n = r.get("n_seeds", 1)
        rows.append(f"| {LABEL.get(name, name)} | {n} | {_pm(c['pixel']['mIoU'], r.get('clean_std', 0), n)} | "
                    f"{_f(iou['intact'])} | {_f(iou['damaged'])} | "
                    f"{_f(iou['destroyed'])} | {_f(c['building']['macro_F1'])} | "
                    f"{_pm(float(np.mean(corrupted)), r.get('corr_std', 0), n)} | "
                    f"{_f(params / 1e6, 1) if params else '–'} | {_f(r['summary'].get('train_minutes'), 0)} |")
    return rows


def table_grid(runs: dict) -> list[str]:
    head = "| Model | clean | " + " | ".join(SHOW_CONDS) + " |"
    rows = [head, "|" + "---|" * (len(SHOW_CONDS) + 2)]
    for name, r in runs.items():
        g = r["grid"]
        vals = [_f(g[c]["pixel"]["mIoU"]) if c in g else "–" for c in ["clean", *SHOW_CONDS]]
        rows.append(f"| {LABEL.get(name, name)} | " + " | ".join(vals) + " |")
    return rows


def table_gate(runs: dict) -> list[str]:
    rows = ["| Model | " + " | ".join(["clean", *SHOW_CONDS]) + " |", "|" + "---|" * (len(SHOW_CONDS) + 2)]
    for name, r in runs.items():
        g = r["grid"]
        if not name.startswith("gated") or "gate" not in g["clean"]:
            continue
        vals = [_f(g[c]["gate"]["w_opt_mean"], 2) if c in g and "gate" in g[c] else "–" for c in ["clean", *SHOW_CONDS]]
        rows.append(f"| {LABEL.get(name, name)} | " + " | ".join(vals) + " |")
    return rows


def table_selective(runs: dict) -> list[str]:
    rows = ["| Model | T | ECE raw | ECE cal | AURC | missed destroyed caught @20% (max-prob) | @20% (triage) |",
            "|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        s = r["selective"]
        if not s:
            continue
        c = s["conditions"]["clean"]
        rows.append(f"| {LABEL.get(name, name)} | {_f(s['temperature'], 2)} | {_f(c['ECE_raw'])} | {_f(c['ECE_cal'])} | "
                    f"{_f(c['AURC'], 4)} | {_f(c.get('missed_destroyed_caught@20'), 2)} | "
                    f"{_f(c.get('missed_destroyed_caught_triage@20'), 2)} |")
    rows.append("")
    rows.append("Random flagging of 20 % of buildings catches 0.20 of the missed destroyed buildings in expectation.")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=None, help="one seed; default: mean over all seeds")
    ap.add_argument("--final", action="store_true", help="use the round-3 final runs (results/final_*)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    global LABEL
    if args.final:
        LABEL = FINAL_LABEL
        runs = collect(Path(args.results), args.split, args.seed, prefix="final_", order=FINAL_ORDER)
    else:
        runs = collect(Path(args.results), args.split, args.seed)
    seeds = "mean over seeds" if args.seed is None else f"seed {args.seed}"
    lines = [f"# Result tables ({'final' if args.final else 'rounds 1-2'}, {args.split}, {seeds})", "",
             "Generated by `scripts/make_tables.py` from `results/*/`; do not edit by hand.", "",
             "## Clean performance and robustness (pixel mIoU inside footprints)", "", *table_main(runs), "",
             "## Selected corruption conditions (pixel mIoU)", "", *table_grid(runs), "",
             "## Gate weight on optical (mean w_opt)", "", *table_gate(runs), "",
             "## Calibration and abstention (buildings, clean)", "", *table_selective(runs), ""]
    text = "\n".join(lines)
    out = Path(args.out or f"docs/report/tables_{'final_' if args.final else ''}{args.split}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
