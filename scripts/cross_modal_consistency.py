"""How similar are the learned optical and SAR common embeddings inside intact / damaged / destroyed footprints?

    python scripts/cross_modal_consistency.py --run results/final_gated_sar_xm_s0 --split test --cache-dir ...

Writes <run>/cross_modal_<split>.json: mean cosine per class (pixels at the embedding resolution) on clean
tiles and on tiles with missing SAR / L=1 speckle. Only for models trained with a cross-modal head.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import _path  # noqa: F401
from gated_fusion.corruptions import SarScale, apply_corruption
from gated_fusion.engine import load_for_eval, make_dataset, make_loader, to_device
from gated_fusion.utils import write_json

CONDITIONS = {"clean": ("clean", 0), "sar_missing": ("sar_missing", 1), "sar_speckle_L1": ("sar_speckle", 1)}
CLASSES = ("intact", "damaged", "destroyed")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache-dir")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-tiles", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    model, cfg, dev = load_for_eval(run, device=args.device, cache_dir=args.cache_dir)
    if getattr(model, "xm_opt", None) is None:
        raise SystemExit("model has no cross-modal head")
    ds = make_dataset(cfg, args.split, train=False)
    if args.max_tiles:
        ds.ids = ds.ids[: args.max_tiles]
    scale = SarScale.from_stats(ds.sar_stats)
    out = {}
    for name, spec in CONDITIONS.items():
        sums, counts = torch.zeros(3), torch.zeros(3)
        for i, batch in enumerate(make_loader(ds, 1, False, 0, 0)):
            batch = to_device(batch, dev)
            batch = apply_corruption(batch, spec[0], spec[1], scale=scale, seed=1000 + i)
            model(batch)
            zo, zs = model.cross_modal_pair
            cos = F.cosine_similarity(zo.float(), zs.float(), dim=1).cpu()
            t = F.interpolate(batch["target"][:, None].float(), size=cos.shape[-2:], mode="nearest")[:, 0].long().cpu()
            for c in range(3):
                sel = t == c
                sums[c] += cos[sel].sum()
                counts[c] += sel.sum()
        out[name] = {k: (float(sums[c] / counts[c]) if counts[c] else None) for c, k in enumerate(CLASSES)}
    write_json(run / f"cross_modal_{args.split}.json", out)
    print(out)


if __name__ == "__main__":
    main()
