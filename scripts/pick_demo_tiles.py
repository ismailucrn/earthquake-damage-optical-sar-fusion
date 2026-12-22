"""Rank test tiles as live-demo candidates (tiles the main model handles well).

    python scripts/pick_demo_tiles.py --run demo/final_gated_het_s0 --cache-dir data/cache --out demo/tile_ranking.json

Only test-split tiles are scored (never seen in training). A tile qualifies when all three
classes are present and it has at least --min-destroyed destroyed buildings; it is ranked by
the share of destroyed buildings found on clean input, minus the share missed silently
(accepted as intact). These are hand-picked good cases for a demo, not a representative
sample: the overall test numbers are in results/ and the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gated_fusion.data.io import load_cached  # noqa: E402
from gated_fusion.demo_core import DamageAssessor, tile_summary  # noqa: E402


def score(s: dict) -> float:
    d = max(s["destroyed_true"], 1)
    return (s["destroyed_found"] - s["destroyed_missed"]) / d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split", default="data/splits/test.txt")
    ap.add_argument("--min-destroyed", type=int, default=5)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="demo/tile_ranking.json")
    args = ap.parse_args()
    a = DamageAssessor(args.run, device=args.device, cache_dir=args.cache_dir)
    ids = [t.strip() for t in Path(args.split).read_text().split() if t.strip()]
    rows = []
    for tid in ids:
        path = Path(args.cache_dir) / f"{tid}.npz"
        if not path.exists():
            continue
        tile = load_cached(args.cache_dir, tid)
        res = a.assess(tile)
        if len(res["gt"]) == 0 or len(np.unique(res["gt"])) < 3:
            continue
        s = tile_summary(res)
        if s["destroyed_true"] < args.min_destroyed:
            continue
        rows.append({"tile": tid, "score": round(score(s), 3), **s})
    rows.sort(key=lambda r: -r["score"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"run": args.run, "split": args.split, "candidates": rows}, indent=1))
    for r in rows[:args.top]:
        print(f"{r['tile']}  score {r['score']:.2f}  destroyed {r['destroyed_true']}: found {r['destroyed_found']}, "
              f"team {r['destroyed_team']}, damaged {r['destroyed_as_damaged']}, missed {r['destroyed_missed']}  "
              f"| {r['n']} buildings, team {r['team']}")


if __name__ == "__main__":
    main()
