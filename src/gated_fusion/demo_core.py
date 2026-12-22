"""Model-side logic of the Gradio demo (kept here so it is testable without gradio).

``DamageAssessor`` loads a trained run plus the val-fitted calibration from
``error_analysis_<split>.json`` (temperature, abstention threshold, reason thresholds),
applies an optional test-time corruption to one tile and returns everything the
coordinator view needs: per-building class, confidence, "send a field team" flag with a
reason, the gate weights, and a ranked block list. ``render_*`` turn arrays into RGB images.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .calibration import apply_temperature
from .corruptions import SarScale, apply_corruption
from .data.bright import IMAGENET_MEAN, IMAGENET_STD, load_sar_stats, tile_tensors
from .engine import load_for_eval, sar_stats_path
from .metrics import building_instances, building_predictions
from .quality_signals import signals as quality_signals
from .triage import REASON_TEXT, REASONS, abstention_reasons, block_priority

CLASS_COLORS = np.array([[46, 160, 67], [245, 159, 0], [214, 40, 40]], dtype=np.uint8)  # intact, damaged, destroyed
ABSTAIN_COLOR = np.array([66, 99, 235], dtype=np.uint8)  # "send a field team"
CLASS_LABELS = ("intact", "damaged", "destroyed")
DEFAULT_REASON_THR = {"shift_max": 0.2, "ncc0_min": 0.05, "peak_min": 0.05, "log_enl_min": 0.5}


class DamageAssessor:
    def __init__(self, run_dir: str | Path, ckpt: str = "best.pt", device: str = "auto",
                 cache_dir: str | None = None, calibration: str | Path | None = None) -> None:
        self.model, self.cfg, self.device = load_for_eval(run_dir, ckpt, device, cache_dir)
        self.sar_stats = load_sar_stats(sar_stats_path(self.cfg))
        self.scale = SarScale.from_stats(self.sar_stats)
        self.temperature, self.threshold, self.reason_thr = 1.0, 0.6, dict(DEFAULT_REASON_THR)
        cal = Path(calibration) if calibration else None
        if cal is None:
            found = sorted(Path(run_dir).glob("error_analysis_*.json"))
            cal = found[0] if found else None
        if cal is not None and cal.exists():
            c = json.loads(cal.read_text())
            self.temperature, self.threshold = c["temperature"], c["confidence_threshold"]
            self.reason_thr = c["reason_thresholds"]
            self.calibration_source = (f"fitted on {c.get('fitted_on', 'val/clean')} "
                                       f"(T = {self.temperature:.2f}, confidence threshold = {self.threshold:.2f})")
        else:
            self.calibration_source = "defaults"

    @torch.no_grad()
    def assess(self, tile: dict, kind: str = "clean", severity: float = 0.0, other_pre: np.ndarray | None = None,
               seed: int = 2023, block_px: int = 256) -> dict:
        """tile = {"pre", "post", "label"} raw arrays from the cache (label gives the footprints)."""
        batch = tile_tensors(tile["pre"], tile["post"], tile["label"], self.sar_stats, self.cfg["task"], "demo")
        batch = {k: (v[None].to(self.device) if torch.is_tensor(v) else [v]) for k, v in batch.items()}
        if kind != "clean":
            other = None
            if kind == "optical_swap":
                other_pre = other_pre if other_pre is not None else np.rot90(tile["pre"], 2, axes=(-2, -1))
                other = ((torch.from_numpy(np.ascontiguousarray(other_pre)).float() - torch.from_numpy(IMAGENET_MEAN))
                         / torch.from_numpy(IMAGENET_STD))[None].to(self.device)
            batch = apply_corruption(batch, kind, severity, self.scale, seed=seed, other_optical=other)
        logits = self.model(batch)
        probs = F.softmax(logits.float(), 1)[0].cpu().numpy()
        label = tile["label"]
        b = building_predictions(probs, label, self.cfg["task"])
        p = apply_temperature(b["mean_probs"], self.temperature) if len(b["gt"]) else b["mean_probs"]
        sig = quality_signals(batch, self.scale)[0].float().cpu().numpy()
        n = len(p)
        reason_idx = int(abstention_reasons(sig[None], self.reason_thr)[0])
        conf = p.max(1) if n else np.zeros(0)
        abstain = conf < self.threshold
        lw = getattr(self.model, "last_weights", None)
        w_opt = float(lw[0, 0]) if lw is not None else None
        tid = np.array(["tile"] * n)
        blocks = block_priority(tid, b["cy"], b["cx"], p[:, 2] if n else np.zeros(0), b["area"], block_px)
        return {
            "probs": probs, "p": p if n else np.zeros((0, 3)), "pred": p.argmax(1) if n else np.zeros(0, int),
            "conf": conf, "abstain": abstain,
            "p_destroyed": p[:, 2] if n else np.zeros(0), "gt": b["gt"], "area": b["area"],
            "cy": b["cy"], "cx": b["cx"], "signals": sig, "w_opt": w_opt,
            "reason": REASONS[reason_idx], "reason_text": REASON_TEXT[REASONS[reason_idx]],
            "blocks": blocks, "optical_view": batch["optical"][0].cpu().numpy(),
            "sar_view": self.scale.to_raw(batch["sar"][0].float()).cpu().numpy(),
        }

    def building_rows(self, res: dict, only_abstained: bool = False, limit: int = 60) -> list[list]:
        """Table rows: id, truth, model says, confidence, decision, why.

        Field-team buildings come first (least confident first), then accepted ones. The
        "why" is per building: the two classes the model is torn between, plus the tile's
        input warning when the quality signals flag one.
        """
        rows = []
        order = np.lexsort((res["conf"], ~res["abstain"]))  # abstained first, then by confidence
        for i in order:
            if only_abstained and not res["abstain"][i]:
                continue
            ab = bool(res["abstain"][i])
            rows.append([int(i), CLASS_LABELS[int(res["gt"][i])], CLASS_LABELS[int(res["pred"][i])],
                         round(float(res["conf"][i]), 2), "send a team" if ab else "accepted",
                         building_reason(res["p"][i], res["reason"]) if ab else ""])
            if len(rows) >= limit:
                break
        return rows


def building_reason(p_row: np.ndarray, tile_reason: str) -> str:
    """Why one building goes to a field team: its top two classes, and any tile-level input warning."""
    top = np.argsort(-np.asarray(p_row))[:2]
    torn = (f"torn between {CLASS_LABELS[top[0]]} ({p_row[top[0]]:.2f}) "
            f"and {CLASS_LABELS[top[1]]} ({p_row[top[1]]:.2f})")
    if tile_reason == "model_uncertain":
        return torn
    short = REASON_TEXT[tile_reason].split(":")[0].split(" (")[0]  # full text is shown under the gate bars
    return f"{short}; {torn}"


def tile_summary(res: dict) -> dict:
    """Counts for the coordinator view: accepted per class, sent to a team, and (from the
    ground truth) what happened to the truly destroyed buildings."""
    pred, ab, gt = res["pred"], res["abstain"], res["gt"]
    out = {c: int(((pred == i) & ~ab).sum()) for i, c in enumerate(CLASS_LABELS)}
    d = gt == 2
    out.update(n=int(len(pred)), team=int(ab.sum()), destroyed_true=int(d.sum()),
               destroyed_found=int((d & ~ab & (pred == 2)).sum()), destroyed_team=int((d & ab).sum()),
               destroyed_as_damaged=int((d & ~ab & (pred == 1)).sum()),
               destroyed_missed=int((d & ~ab & (pred == 0)).sum()))
    return out


# --------------------------------------------------------------------------- rendering
def optical_to_rgb(optical_norm: np.ndarray) -> np.ndarray:
    x = optical_norm * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(np.moveaxis(x, 0, -1), 0, 255).astype(np.uint8)


def sar_to_rgb(sar_raw: np.ndarray, p99: float = 164.0) -> np.ndarray:
    g = np.clip(sar_raw[0] / max(p99, 1e-6) * 255, 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, -1)


def render_buildings(base_rgb: np.ndarray, label: np.ndarray, cls: np.ndarray,
                     abstain: np.ndarray | None = None, alpha: float = 0.6) -> np.ndarray:
    """Colour each building footprint by class (abstained ones in blue) over a dimmed base image."""
    inst, _ = building_instances(label)
    out = (base_rgb.astype(np.float32) * 0.5)
    if not len(cls):
        return out.astype(np.uint8)
    colors = CLASS_COLORS[np.asarray(cls, int)].astype(np.float32)
    if abstain is not None:
        colors[np.asarray(abstain, bool)] = ABSTAIN_COLOR
    m = inst > 0
    out[m] = (1 - alpha) * out[m] + alpha * colors[inst[m] - 1]
    return np.clip(out, 0, 255).astype(np.uint8)
