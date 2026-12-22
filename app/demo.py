"""Gradio demo: pick a tile, corrupt an input, see the damage map and the buildings
the model sends to a field team (with a reason) plus the block visiting order.

    pip install gradio
    python app/demo.py --run results/final_gated_het_s0 --tiles app/examples --cache-dir data/cache \
        --default-tile turkey-earthquake_00000918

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
from gated_fusion.demo_core import (DamageAssessor, optical_to_rgb, render_buildings, sar_to_rgb,  # noqa: E402
                                    tile_summary)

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

INPUT_PX = 460  # input image height: headline and both inputs fit a 900 px window without scrolling


def tile_ids(tiles_dir: Path) -> list[str]:
    ids = sorted(p.stem for p in Path(tiles_dir).glob("*.npz") if p.stem != "sar_stats")
    if not ids:
        raise SystemExit(f"no cached tiles (*.npz) in {tiles_dir}")
    return ids


COLORS = {"intact": "#2EA043", "damaged": "#F59F00", "destroyed": "#D62828", "team": "#4263EB"}


def _stat(value, label: str, color: str, sub: str = "") -> str:
    sub = f"<div style='font-size:13px;color:#6b7280'>{sub}</div>" if sub else ""
    return (f"<div style='flex:1;border-top:6px solid {color};padding:10px 12px;background:#fff;border-radius:6px'>"
            f"<div style='font-size:40px;font-weight:700;line-height:1.1;color:{color}'>{value}</div>"
            f"<div style='font-size:15px;color:#111827'>{label}</div>{sub}</div>")


def headline_html(s: dict, clean: dict | None, condition: str) -> str:
    """Big numbers for the chosen condition; the clean run in small type when they differ."""
    def was(key):
        return f"clean: {clean[key]}" if clean is not None else ""
    cards = [_stat(s["intact"], "accepted as intact", COLORS["intact"], was("intact")),
             _stat(s["damaged"], "accepted as damaged", COLORS["damaged"], was("damaged")),
             _stat(s["destroyed"], "accepted as destroyed", COLORS["destroyed"], was("destroyed")),
             _stat(s["team"], "send a field team", COLORS["team"], was("team"))]
    d = s["destroyed_true"]
    truth = (f"<b>Truly destroyed in this tile: {d}</b> → found {s['destroyed_found']} · "
             f"sent to a team {s['destroyed_team']} · called damaged {s['destroyed_as_damaged']} · "
             f"<b>missed silently {s['destroyed_missed']}</b>")
    return (f"<div style='font-size:15px;color:#374151;margin-bottom:6px'>{s['n']} buildings · input: "
            f"<b>{condition}</b></div><div style='display:flex;gap:10px'>{''.join(cards)}</div>"
            f"<div style='font-size:15px;margin-top:8px;color:#111827'>{truth}</div>")


def _gate_bar(w_opt: float, label: str) -> str:
    """One stacked bar; the values sit in the label line so they stay readable at any width."""
    o = round(100 * w_opt)
    return (f"<div style='margin:6px 0'><div style='font-size:14px;color:#374151'>{label}: "
            f"<b style='color:#257DE0'>optical {w_opt:.2f}</b> · <b style='color:#111827'>SAR {1 - w_opt:.2f}</b></div>"
            f"<div style='display:flex;height:22px;border-radius:5px;overflow:hidden'>"
            f"<div style='width:{o}%;background:#257DE0'></div>"
            f"<div style='width:{100 - o}%;background:#374151'></div></div></div>")


def gate_html(res: dict, clean: dict | None, condition: str) -> str:
    if res["w_opt"] is None:
        return "Model without a gate."
    bars = _gate_bar(clean["w_opt"], "Clean input") if clean is not None else ""
    bars += _gate_bar(res["w_opt"], condition)
    check = "inputs look normal" if res["reason"] == "model_uncertain" else res["reason_text"]
    return (f"<div style='font-size:15px;font-weight:600'>Which sensor the gate trusts</div>{bars}"
            f"<div style='font-size:14px;color:#374151;margin-top:4px'>Input check: {check}</div>")


def make_runner(assessor: DamageAssessor, tiles_dir: Path):
    """Returns run(tile_id, corruption) -> the UI outputs (headline, truth, clean map, condition map,
    gate, building table, optical input, SAR input, block list)."""
    ids = tile_ids(tiles_dir)

    def run(tile_id: str, corruption: str):
        tile = load_cached(tiles_dir, tile_id)
        other = next((load_cached(tiles_dir, i)["pre"] for i in ids if i != tile_id), None)
        kind, sev = CORRUPTIONS[corruption]
        res = assessor.assess(tile, kind, sev, other_pre=other)
        clean = assessor.assess(tile) if kind != "clean" else None
        opt = optical_to_rgb(res["optical_view"])
        sar = sar_to_rgb(res["sar_view"])
        base_opt = optical_to_rgb((clean or res)["optical_view"])
        base_sar = sar_to_rgb((clean or res)["sar_view"])
        truth = render_buildings(base_opt, tile["label"], res["gt"])
        ref = clean or res
        clean_map = render_buildings(base_sar, tile["label"], ref["pred"], ref["abstain"])
        cond_map = render_buildings(sar, tile["label"], res["pred"], res["abstain"])
        s = tile_summary(res)
        head = headline_html(s, tile_summary(clean) if clean is not None else None, corruption)
        gate = gate_html(res, clean, corruption)
        blocks = [[r["block_y"], r["block_x"], round(r["score"] / 1000, 1), round(r["expected_destroyed"], 2),
                   r["n_buildings"]]
                  for r in res["blocks"][:10]]
        return head, truth, clean_map, cond_map, gate, assessor.building_rows(res), opt, sar, blocks

    return run


def build_ui(assessor: DamageAssessor, tiles_dir: Path, default_tile: str | None = None,
             default_condition: str = "Clean"):
    import gradio as gr

    ids = tile_ids(tiles_dir)
    run = make_runner(assessor, tiles_dir)
    legend = " · ".join(f"<span style='color:{c};font-weight:700'>■</span> {n}" for n, c in
                        [("intact", COLORS["intact"]), ("damaged", COLORS["damaged"]),
                         ("destroyed", COLORS["destroyed"]), ("send a field team", COLORS["team"])])
    with gr.Blocks(title="Earthquake damage triage: optical + SAR") as ui:
        gr.Markdown("## Earthquake damage triage · optical (before) + SAR (after) · BRIGHT Türkiye 2023")
        with gr.Row():
            start = default_tile if default_tile in ids else ids[0]
            tile = gr.Dropdown(ids, value=start, label="Tile")
            corr = gr.Dropdown(list(CORRUPTIONS), value=default_condition, label="Break an input")
            go = gr.Button("Assess", variant="primary")
        head = gr.HTML()
        with gr.Row():
            o_img = gr.Image(label="Input 1 · optical, before (as the model sees it)", height=INPUT_PX)
            s_img = gr.Image(label="Input 2 · SAR radar, after (as the model sees it)", height=INPUT_PX)
        gr.HTML(f"<div style='font-size:15px'>{legend}</div>")
        with gr.Row():
            t_img = gr.Image(label="Ground truth (on optical)")
            c_img = gr.Image(label="Model, clean input")
            p_img = gr.Image(label="Model, chosen input")
        gate = gr.HTML()
        table = gr.Dataframe(headers=["building", "truth", "model says", "confidence", "decision", "why"],
                             label="Buildings (field-team ones first, least confident first)", wrap=True)
        with gr.Accordion("Block visiting order", open=False):
            blocks = gr.Dataframe(headers=["block row", "block col", "priority (sum P(destroyed) x area, k px)",
                                           "expected destroyed", "buildings"],
                                  label="256 px blocks, large likely-destroyed buildings first")
        gr.Markdown(f"Calibration: {assessor.calibration_source}. Thresholds are fixed on validation; "
                    "the demo does not tune them.")
        outs = [head, t_img, c_img, p_img, gate, table, o_img, s_img, blocks]
        go.click(run, [tile, corr], outs)
        ui.load(run, [tile, corr], outs)
    return ui


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tiles", default="app/examples")
    ap.add_argument("--cache-dir", help="data cache on this machine (for sar_stats.json)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--default-tile", help="tile selected when the page opens (e.g. turkey-earthquake_00000918)")
    ap.add_argument("--default-condition", default="Clean", choices=list(CORRUPTIONS))
    args = ap.parse_args()
    assessor = DamageAssessor(args.run, args.ckpt, args.device, args.cache_dir)
    build_ui(assessor, Path(args.tiles), args.default_tile, args.default_condition).launch(server_port=args.port)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
