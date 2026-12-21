"""Learned abstention score ("doubt"): which buildings should go to a field team?

The default rule flags buildings whose calibrated top probability is low. It cannot see that a building
called *intact* with 0.85 sits on a tile whose SAR is missing, or that the gate has moved almost all
weight to optical, which cannot show damage. The doubt model is a small logistic regression, fitted on
**validation** buildings only (all corruption conditions pooled), that predicts whether a building's
label is wrong from:

- calibrated class probabilities, top probability, margin and entropy;
- the tile's quality signals (alignment, speckle, missing flags) and the gate's optical weight;
- log building area.

Errors on truly damaged / destroyed buildings are up-weighted (inverse class frequency), because missing
them is what the coordinator cares about. Confidence = 1 − P(error), so it plugs into the same
risk–coverage machinery as the top probability.
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = ["p_intact", "p_damaged", "p_destroyed", "p_max", "margin", "entropy",
                 "ncc0", "ncc_peak", "shift", "log_enl", "opt_missing", "sar_missing", "w_opt", "log_area"]


def features(p_cal: np.ndarray, signals: np.ndarray, w_opt: np.ndarray, area: np.ndarray) -> np.ndarray:
    """(N, 3) calibrated probabilities, (N, 6) signals, (N,) gate weight, (N,) area -> (N, F)."""
    s = np.sort(p_cal, 1)
    pc = np.clip(p_cal, 1e-12, 1)
    ent = -(pc * np.log(pc)).sum(1)
    sig = np.nan_to_num(np.asarray(signals, float), nan=0.0)
    w = np.where(np.isfinite(w_opt), w_opt, 0.5)  # ungated models: equal weights
    x = np.column_stack([p_cal, s[:, -1], s[:, -1] - s[:, -2], ent, sig, w, np.log1p(np.asarray(area, float))])
    return x.astype(np.float64)


def class_weights(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Per-sample weight = inverse frequency of the true class, normalised to mean 1."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    inv = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    w = inv[y]
    return w / w.mean()


class DoubtModel:
    """Standardised logistic regression, L2-regularised, fitted with Newton steps (no extra dependencies)."""

    def __init__(self, l2: float = 1.0, iters: int = 50):
        self.l2, self.iters = l2, iters
        self.mu = self.sd = self.coef = None

    def fit(self, x: np.ndarray, err: np.ndarray, weight: np.ndarray | None = None) -> "DoubtModel":
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        z = np.column_stack([np.ones(len(x)), (x - self.mu) / self.sd])
        w = np.ones(len(x)) if weight is None else weight
        beta = np.zeros(z.shape[1])
        reg = np.full(z.shape[1], self.l2)
        reg[0] = 0.0  # no penalty on the intercept
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(z @ beta, -30, 30)))
            g = z.T @ (w * (p - err)) + reg * beta
            h = (z * (w * p * (1 - p))[:, None]).T @ z + np.diag(reg) + 1e-9 * np.eye(len(beta))
            step = np.linalg.solve(h, g)
            beta -= step
            if np.abs(step).max() < 1e-8:
                break
        self.coef = beta
        return self

    def p_error(self, x: np.ndarray) -> np.ndarray:
        z = np.column_stack([np.ones(len(x)), (x - self.mu) / self.sd])
        return 1 / (1 + np.exp(-np.clip(z @ self.coef, -30, 30)))

    def confidence(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.p_error(x)

    def to_dict(self) -> dict:
        return {"features": FEATURE_NAMES, "intercept": float(self.coef[0]),
                "coef_standardised": dict(zip(FEATURE_NAMES, map(float, self.coef[1:]))), "l2": self.l2}
