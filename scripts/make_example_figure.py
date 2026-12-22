"""Qualitative figure for the report: optical, SAR, ground truth and prediction (with field-team buildings)
for a few tiles and input conditions, using the demo's model and calibration.

    python scripts/make_example_figure.py --run demo/final_gated_het_s0 --tiles demo/examples --cache-dir demo \\
        --rows turkey-earthquake_00000224:clean turkey-earthquake_00000224:sar_speckle:1 \\
               turkey-earthquake_00000918:clean turkey-earthquake_00000918:sar_speckle:1 \\
        --out docs/report/figures/examples.png

Imagery: BRIGHT (optical and labels CC-BY-NC-4.0, SAR CC-BY-4.0).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from gated_fusion.data.io import load_cached
from gated_fusion.demo_core import (ABSTAIN_COLOR, CLASS_COLORS, CLASS_LABELS, DamageAssessor, optical_to_rgb,
                                    render_buildings, sar_to_rgb)

COND_LABEL = {"clean": "clean", "sar_speckle": "strong speckle (L={sev:g})", "sar_missing": "SAR missing",
              "optical_missing": "optical missing", "optical_swap": "wrong optical tile",
              "sar_shift": "SAR shift {sev:g} px", "optical_cloud": "clouds {sev:.0%}"}


def parse_row(s: str) -> tuple[str, str, float]:
    parts = s.split(":")
    return parts[0], parts[1] if len(parts) > 1 else "clean", float(parts[2]) if len(parts) > 2 else 0.0


def crop_box(label: np.ndarray, size: int) -> tuple[slice, slice]:
    """Square crop centred on the densest building area (whole tile if size >= tile)."""
    h, w = label.shape
    if size >= min(h, w):
        return slice(0, h), slice(0, w)
    from scipy import ndimage

    dens = ndimage.uniform_filter((label > 1).astype(float) * 3 + (label > 0), size)
    y, x = np.unravel_index(np.argmax(dens), dens.shape)
    y0 = int(np.clip(y - size // 2, 0, h - size))
    x0 = int(np.clip(x - size // 2, 0, w - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--rows", nargs="+", required=True, help="tile_id[:kind[:severity]]")
    ap.add_argument("--crop", type=int, default=512, help="crop size in px around the densest damage")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="docs/report/figures/examples.png")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    assessor = DamageAssessor(args.run, device=args.device, cache_dir=args.cache_dir)
    rows = [parse_row(r) for r in args.rows]
    fig, axes = plt.subplots(len(rows), 4, figsize=(10, 2.95 * len(rows)), squeeze=False)
    tiles = sorted(p.stem for p in Path(args.tiles).glob("*.npz"))
    for i, (tid, kind, sev) in enumerate(rows):
        tile = load_cached(args.tiles, tid)
        other = next((load_cached(args.tiles, t)["pre"] for t in tiles if t != tid), None)
        res = assessor.assess(tile, kind, sev, other_pre=other)
        ys, xs = crop_box(tile["label"], args.crop)
        opt = optical_to_rgb(res["optical_view"])
        sar = sar_to_rgb(res["sar_view"])
        gt = render_buildings(opt, tile["label"], res["gt"])
        pred = render_buildings(sar, tile["label"], res["pred"], res["abstain"])
        n_d = int((res["gt"] == 2).sum())
        caught = int(((res["gt"] == 2) & res["abstain"]).sum())
        missed = int(((res["gt"] == 2) & ~res["abstain"] & (res["pred"] == 0)).sum())
        found = int(((res["gt"] == 2) & ~res["abstain"] & (res["pred"] == 2)).sum())
        as_damaged = n_d - caught - missed - found
        w = f"w_opt {res['w_opt']:.2f}" if res["w_opt"] is not None else ""
        cond = COND_LABEL.get(kind, kind).format(sev=sev)
        panels = [(opt, "pre-event optical"), (sar, f"post-event SAR, {cond}"), (gt, "ground truth"),
                  (pred, f"prediction · {w}")]
        for j, (img, title) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img[ys, xs])
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(title, fontsize=8)
        axes[i, 0].set_ylabel(f"{tid.split('_')[-1]}\n{cond}", fontsize=8)
        # counts cover the whole tile, not only the crop; "missed silently" = accepted as intact
        caption = (f"whole tile: {n_d} destroyed · {found} found · {caught} sent to team\n"
                   f"{as_damaged} accepted as damaged · {missed} missed silently")
        axes[i, 3].set_xlabel(caption, fontsize=6.5)
        print(tid, cond, w, "|", caption.replace("\n", " · "))
    handles = [Patch(color=CLASS_COLORS[k] / 255, label=CLASS_LABELS[k]) for k in range(3)]
    handles.append(Patch(color=ABSTAIN_COLOR / 255, label="sent to a field team"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    print(out)


if __name__ == "__main__":
    main()
