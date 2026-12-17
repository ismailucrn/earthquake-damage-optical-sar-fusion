"""Building-level calibration: temperature scaling and expected calibration error.

The unit of decision is a building, so calibration is fitted on per-building mean
class probabilities ``P`` (N, K) from evaluate(..., keep_buildings=True).
Temperature scaling on probabilities: p_T ∝ p^(1/T), i.e. softmax(log p / T).
T is fitted on the **validation** split only and then applied unchanged to test.
"""
from __future__ import annotations

import numpy as np


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-12, 1.0)) / t
    logp -= logp.max(1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(1, keepdims=True)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))


def fit_temperature(probs: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None) -> float:
    """Grid search (log-spaced, then refined) for the T minimising NLL. Robust and dependency-free."""
    if len(y) == 0:
        return 1.0
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 121)) if grid is None else grid
    losses = [nll(apply_temperature(probs, t), y) for t in grid]
    best = int(np.argmin(losses))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 41)
    losses = [nll(apply_temperature(probs, t), y) for t in fine]
    return float(fine[int(np.argmin(losses))])


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    if len(y) == 0:
        return float("nan")
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def classwise_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> list[float]:
    """One-vs-rest ECE per class (useful for the rare 'destroyed' class)."""
    out = []
    for c in range(probs.shape[1]):
        p = probs[:, c]
        t = (y == c).astype(float)
        edges = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
        total = 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                total += m.mean() * abs(t[m].mean() - p[m].mean())
        out.append(float(total))
    return out
