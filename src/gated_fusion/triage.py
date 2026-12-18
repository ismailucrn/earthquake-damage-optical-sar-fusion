"""Coordinator-facing triage: why a building was sent to the field team, what went wrong,
and which blocks to visit first.

* ``abstention_reasons`` turns the gate's quality signals (and weights) of a building's tile
  into a reason label, so the coordinator knows what to check ("SAR missing",
  "misalignment suspected", ...). Thresholds come from the CLEAN **validation** tiles.
* ``error_categories`` splits buildings into the error types of the I14 error analysis.
* ``block_priority`` aggregates per-building P(destroyed) x footprint area into blocks
  and ranks them, i.e. a visiting order for search-and-rescue teams.
"""
from __future__ import annotations

import numpy as np

# signal columns, see quality_signals.signals
NCC0, PEAK, SHIFT, LOG_ENL, OPT_MISSING, SAR_MISSING = range(6)

REASONS = ("sar_missing", "optical_missing", "misalignment", "high_speckle", "optical_conflict",
           "model_uncertain")
REASON_TEXT = {
    "sar_missing": "SAR missing: no post-event evidence",
    "optical_missing": "Optical missing: footprint context only",
    "misalignment": "Misalignment suspected between optical and SAR",
    "high_speckle": "High SAR speckle",
    "optical_conflict": "Optical and SAR disagree (wrong or outdated optical tile?)",
    "model_uncertain": "Model uncertain (inputs look normal)",
}
# corruption kind of a grid condition -> the reason a correct explanation would give
EXPECTED_REASON = {
    "clean": "model_uncertain", "optical_cloud": "model_uncertain",
    "sar_missing": "sar_missing", "optical_missing": "optical_missing",
    "sar_shift": "misalignment", "sar_speckle": "high_speckle", "optical_swap": "optical_conflict",
}


def fit_reason_thresholds(clean_signals: np.ndarray, q: float = 0.05) -> dict:
    """Per-tile signals (N, 6) of CLEAN validation tiles -> outlier thresholds.

    A tile is suspicious when a signal falls outside the central (1 - q) of clean tiles.
    """
    s = np.asarray(clean_signals, dtype=float)
    s = s[np.isfinite(s).all(1)]
    if not len(s):
        raise ValueError("no finite clean signals to fit thresholds on")
    return {
        "shift_max": float(np.quantile(s[:, SHIFT], 1 - q)),
        "ncc0_min": float(np.quantile(s[:, NCC0], q)),
        "peak_min": float(np.quantile(s[:, PEAK], q)),
        "log_enl_min": float(np.quantile(s[:, LOG_ENL], q)),
        "q": q,
    }


def abstention_reasons(sig: np.ndarray, thr: dict) -> np.ndarray:
    """sig (N, 6) per building (its tile's signals) -> reason index into REASONS, first rule wins.

    Order: missing inputs, then alignment (a shift moves the correlation peak away from zero),
    then speckle, then low correlation at any shift (optical shows another place or time).
    """
    sig = np.asarray(sig, dtype=float)
    out = np.full(len(sig), REASONS.index("model_uncertain"), dtype=np.int64)
    undecided = np.ones(len(sig), bool)

    def assign(mask, name):
        nonlocal undecided
        m = mask & undecided
        out[m] = REASONS.index(name)
        undecided &= ~m

    assign(sig[:, SAR_MISSING] > 0.5, "sar_missing")
    assign(sig[:, OPT_MISSING] > 0.5, "optical_missing")
    assign((sig[:, SHIFT] > thr["shift_max"]) & (sig[:, NCC0] < thr["ncc0_min"]), "misalignment")
    assign(sig[:, LOG_ENL] < thr["log_enl_min"], "high_speckle")
    assign(sig[:, PEAK] < thr["peak_min"], "optical_conflict")
    return out


def reason_counts(reasons: np.ndarray, mask: np.ndarray | None = None) -> dict:
    r = reasons if mask is None else reasons[mask]
    return {name: int((r == i).sum()) for i, name in enumerate(REASONS)}


CATEGORIES = ("correct", "missed_destroyed", "missed_damaged", "severity_confusion", "false_alarm")


def error_categories(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """gt/pred in {0 intact, 1 damaged, 2 destroyed} -> index into CATEGORIES."""
    gt, pred = np.asarray(gt), np.asarray(pred)
    cat = np.zeros(len(gt), dtype=np.int64)
    cat[(gt == 2) & (pred == 0)] = CATEGORIES.index("missed_destroyed")
    cat[(gt == 1) & (pred == 0)] = CATEGORIES.index("missed_damaged")
    cat[(gt > 0) & (pred > 0) & (gt != pred)] = CATEGORIES.index("severity_confusion")
    cat[(gt == 0) & (pred > 0)] = CATEGORIES.index("false_alarm")
    return cat


def error_table(gt: np.ndarray, pred: np.ndarray, abstain: np.ndarray) -> dict:
    """Counts per error category, split into accepted vs sent to the field team."""
    cat = error_categories(gt, pred)
    abstain = np.asarray(abstain, bool)
    return {
        "accepted": {c: int(((cat == i) & ~abstain).sum()) for i, c in enumerate(CATEGORIES)},
        "abstained": {c: int(((cat == i) & abstain).sum()) for i, c in enumerate(CATEGORIES)},
    }


def block_priority(tile: np.ndarray, cy: np.ndarray, cx: np.ndarray, p_destroyed: np.ndarray,
                   area: np.ndarray, block_px: int = 256, gt: np.ndarray | None = None) -> list[dict]:
    """Group buildings into ``block_px`` squares per tile and rank blocks by
    score = sum(P(destroyed) * area). ``expected_destroyed`` = sum P(destroyed)."""
    tile = np.asarray(tile)
    by = (np.asarray(cy) // block_px).astype(int)
    bx = (np.asarray(cx) // block_px).astype(int)
    keys = [f"{t}:{y}:{x}" for t, y, x in zip(tile, by, bx)]
    uniq, inv = np.unique(np.asarray(keys), return_inverse=True)
    pd, ar = np.asarray(p_destroyed, float), np.asarray(area, float)
    score = np.bincount(inv, weights=pd * ar, minlength=len(uniq))
    exp_d = np.bincount(inv, weights=pd, minlength=len(uniq))
    n_b = np.bincount(inv, minlength=len(uniq))
    true_d = np.bincount(inv, weights=(np.asarray(gt) == 2).astype(float), minlength=len(uniq)) if gt is not None else None
    rows = []
    for j in np.argsort(-score, kind="stable"):
        t, y, x = uniq[j].rsplit(":", 2)
        row = {"tile": t, "block_y": int(y), "block_x": int(x), "score": float(score[j]),
               "expected_destroyed": float(exp_d[j]), "n_buildings": int(n_b[j])}
        if true_d is not None:
            row["true_destroyed"] = int(true_d[j])
        rows.append(row)
    return rows


def destroyed_recall_at_blocks(rows: list[dict], fractions=(0.05, 0.1, 0.2)) -> dict:
    """Share of truly destroyed buildings inside the top-ranked fraction of blocks
    (visiting blocks in that order). Random order gets ``fraction`` in expectation."""
    total = sum(r["true_destroyed"] for r in rows)
    out = {}
    for f in fractions:
        k = int(np.ceil(f * len(rows)))
        out[f"destroyed_in_top{int(f * 100)}pct_blocks"] = (
            float(sum(r["true_destroyed"] for r in rows[:k]) / total) if total else float("nan"))
    return out
