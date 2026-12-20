"""Define a test-time combination of trained runs as a run directory (no training).

    python scripts/make_combo.py --out results/final_gated_ens_s0 --members final_gated_s0 final_gated_s1 final_gated_s2
    python scripts/make_combo.py --out results/final_gated_fb_s0 --members final_gated_s0 --fallback final_optical_only_s0
    python scripts/make_combo.py --out results/final_gated_tta_s0 --members final_gated_s0 --tta

Writes <out>/run_meta.json with a "combo" entry; evaluate_grid.py, analyze_selective.py, error_analysis.py
and benchmark.py then treat the combination like any other run (engine.load_for_eval builds it).
Members are given relative to the parent of --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _path  # noqa: F401
from gated_fusion.utils import git_commit, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--tta", action="store_true", help="average over horizontal and vertical flips")
    ap.add_argument("--fallback", help="run used for tiles whose --watch input is missing")
    ap.add_argument("--watch", default="sar", choices=["sar", "optical"])
    args = ap.parse_args()
    out = Path(args.out)
    root = out.parent
    for m in args.members + ([args.fallback] if args.fallback else []):
        if not (root / m / "run_meta.json").exists():
            raise SystemExit(f"missing run: {root / m}")
    first = json.loads((root / args.members[0] / "run_meta.json").read_text())
    combo = {"members": args.members, "tta": args.tta, "fallback": args.fallback, "watch": args.watch}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_meta.json", {"combo": combo, "config": first["config"], "git_commit": git_commit()})
    print(json.dumps(combo))


if __name__ == "__main__":
    main()
