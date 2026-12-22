"""Linear CKA between the optical and SAR branch features (per encoder scale), on clean val tiles.

    python scripts/representation_similarity.py --results results --cache-dir /path/cache \\
        --runs final_gated_s0 final_two_branch_aug_s0 final_gated_het_s0 \\
        --pairs final_gated_s0:final_gated_s1 --out results/representation_val.json

For each run: CKA(optical features, SAR features) at the same pixel positions (inside footprints). For each
pair of runs (e.g. two seeds): CKA between their optical branches and between their SAR branches, as a
reference for how similar "the same representation, trained twice" is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
from gated_fusion.engine import load_for_eval, make_dataset, make_loader, to_device
from gated_fusion.representation import branch_features, linear_cka, sample_positions
from gated_fusion.utils import write_json


def collect(run: Path, cache: str | None, n_tiles: int, per_tile: int, device: str):
    model, cfg, dev = load_for_eval(run, device=device, cache_dir=cache)
    ds = make_dataset(cfg, "val", train=False)
    ds.ids = ds.ids[:n_tiles]
    dl = make_loader(ds, 1, False, 0, 0)
    opt, sar = None, None
    for bi, batch in enumerate(dl):
        batch = to_device(batch, dev)
        f_opt, f_sar = branch_features(model, batch)
        g = torch.Generator().manual_seed(bi)  # same positions for every model
        so = sample_positions(f_opt, batch["footprint"], per_tile, g)
        g = torch.Generator().manual_seed(bi)
        ss = sample_positions(f_sar, batch["footprint"], per_tile, g)
        opt = so if opt is None else [torch.cat([a, b]) for a, b in zip(opt, so)]
        sar = ss if sar is None else [torch.cat([a, b]) for a, b in zip(sar, ss)]
    return [o.numpy() for o in opt], [s.numpy() for s in sar]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--cache-dir")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="runA:runB, compared branch by branch")
    ap.add_argument("--tiles", type=int, default=40)
    ap.add_argument("--per-tile", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = Path(args.results)
    names = list(dict.fromkeys(args.runs + [r for p in args.pairs for r in p.split(":")]))
    feats = {n: collect(res / n, args.cache_dir, args.tiles, args.per_tile, args.device) for n in names}
    out = {"tiles": args.tiles, "positions_per_tile": args.per_tile, "split": "val", "scales": [1, 2, 3, 4, 5],
           "opt_vs_sar": {}, "pairs": {}}
    for n in args.runs:
        o, s = feats[n]
        out["opt_vs_sar"][n] = [linear_cka(a, b) for a, b in zip(o, s)]
    for p in args.pairs:
        a, b = p.split(":")
        out["pairs"][p] = {"optical": [linear_cka(x, y) for x, y in zip(feats[a][0], feats[b][0])],
                           "sar": [linear_cka(x, y) for x, y in zip(feats[a][1], feats[b][1])]}
    write_json(args.out, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
