"""Gradio demo: pick a tile, corrupt an input, see the damage map and the buildings
the model sends to a field team (with a reason) plus the block visiting order.

    pip install gradio
    python app/demo.py --run results/final_gated_het_s0 --tiles app/examples --cache-dir data/cache

``--tiles`` holds cached tiles (<id>.npz with pre/post/label, as written by
scripts/prepare_cache.py). Calibration (temperature, abstention threshold, reason
thresholds) is read from <run>/error_analysis_*.json when present.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no telemetry calls
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gated_fusion.data.io import load_cached  # noqa: E402
from gated_fusion.demo_core import (CLASS_LABELS, DamageAssessor, optical_to_rgb, render_buildings,  # noqa: E402
                                    sar_to_rgb)

CORRUPTIONS = {
    "Clean": ("clean", 0.0),
    "SAR shifted 8 px": ("sar_shift", 8.0),
    "SAR shifted 16 px": ("sar_shift", 16.0),
    "Strong speckle (L=1)": ("sar_speckle", 1.0),
    "Optical missing": ("optical_missing", 1.0),
    "Optical from another tile": ("optical_swap", 1.0),
    "SAR missing": ("sar_missing", 1.0),
    "Clouds over optical (30%)": ("optical_cloud", 0.3),
}


def tile_ids(tiles_dir: Path) -> list[str]:
    ids = sorted(p.stem for p in Path(tiles_dir).glob("*.npz") if p.stem != "sar_stats")
    if not ids:
        raise SystemExit(f"no cached tiles (*.npz) in {tiles_dir}")
    return ids


def make_runner(assessor: DamageAssessor, tiles_dir: Path):
    """Returns run(tile_id, corruption) -> the seven UI outputs."""
    ids = tile_ids(tiles_dir)

    def run(tile_id: str, corruption: str):
        tile = load_cached(tiles_dir, tile_id)
        other = next((load_cached(tiles_dir, i)["pre"] for i in ids if i != tile_id), None)
        kind, sev = CORRUPTIONS[corruption]
        res = assessor.assess(tile, kind, sev, other_pre=other)
        opt = optical_to_rgb(res["optical_view"])
        sar = sar_to_rgb(res["sar_view"])
        truth = render_buildings(opt, tile["label"], res["gt"])
        pred = render_buildings(sar, tile["label"], res["pred"], res["abstain"])
        n, n_ab = len(res["pred"]), int(res["abstain"].sum())
        counts = {c: int((res["pred"][~res["abstain"]] == i).sum()) for i, c in enumerate(CLASS_LABELS)}
        gate = (f"Gate: optical {res['w_opt']:.2f} / SAR {1 - res['w_opt']:.2f}" if res["w_opt"] is not None
                else "Model without a gate")
        summary = (f"**{n} buildings**: {counts['intact']} intact, {counts['damaged']} damaged, "
                   f"{counts['destroyed']} destroyed accepted; **{n_ab} sent to a field team**.\n\n"
                   f"{gate}. Tile check: {res['reason_text']}.\n\n"
                   f"Calibration: {assessor.calibration_source}")
        blocks = [[r["block_y"], r["block_x"], round(r["score"] / 1000, 1), round(r["expected_destroyed"], 2),
                   r["n_buildings"]]
                  for r in res["blocks"][:10]]
        return opt, sar, truth, pred, summary, assessor.building_rows(res), blocks

    return run


def build_ui(assessor: DamageAssessor, tiles_dir: Path):
    import gradio as gr

    ids = tile_ids(tiles_dir)
    run = make_runner(assessor, tiles_dir)
    with gr.Blocks(title="Earthquake damage triage: optical + SAR") as ui:
        gr.Markdown("## Earthquake damage triage (BRIGHT Türkiye 2023)\n"
                    "Green intact, orange damaged, red destroyed, **blue = send a field team**.")
        with gr.Row():
            tile = gr.Dropdown(ids, value=ids[0], label="Tile")
            corr = gr.Dropdown(list(CORRUPTIONS), value="Clean", label="Input condition")
            go = gr.Button("Assess", variant="primary")
        with gr.Row():
            o_img = gr.Image(label="Pre-event optical (as the model sees it)")
            s_img = gr.Image(label="Post-event SAR (as the model sees it)")
        with gr.Row():
            t_img = gr.Image(label="Ground truth")
            p_img = gr.Image(label="Prediction + field-team buildings")
        summary = gr.Markdown()
        table = gr.Dataframe(headers=["building", "predicted", "confidence", "P(destroyed)", "status", "reason"],
                             label="Buildings sent to a field team (least confident first)")
        blocks = gr.Dataframe(headers=["block row", "block col", "priority (sum P(destroyed) x area, k px)",
                                       "expected destroyed", "buildings"],
                              label="Block visiting order (256 px blocks, sorted by priority: large likely-destroyed "
                                    "buildings first)")
        go.click(run, [tile, corr], [o_img, s_img, t_img, p_img, summary, table, blocks])
        ui.load(run, [tile, corr], [o_img, s_img, t_img, p_img, summary, table, blocks])
    return ui


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tiles", default="app/examples")
    ap.add_argument("--cache-dir", help="data cache on this machine (for sar_stats.json)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    assessor = DamageAssessor(args.run, args.ckpt, args.device, args.cache_dir)
    build_ui(assessor, Path(args.tiles)).launch(server_port=args.port)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
