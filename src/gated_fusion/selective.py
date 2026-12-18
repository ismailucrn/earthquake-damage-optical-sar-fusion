"""Building-level abstention ("send a field team") and risk-coverage analysis.

A building is *accepted* when its confidence is at least a threshold, otherwise it
is flagged for the field team. Sweeping the threshold gives the risk-coverage
curve; AURC is the area under it (lower is better).

Risk can be the plain error rate, or the error rate restricted to one true class
(e.g. *destroyed*: the fraction of truly destroyed buildings that are accepted but
mislabelled), which is what a search-and-rescue coordinator cares about most.
"""
from __future__ import annotations

import numpy as np


def confidence(probs: np.ndarray, kind: str = "max") -> np.ndarray:
    if kind == "max":
        return probs.max(1)
    if kind == "margin":
        s = np.sort(probs, 1)
        return s[:, -1] - s[:, -2]
    if kind == "destroyed_margin":  # how sure we are about destroyed vs not; 0.5 = coin flip
        return np.abs(2 * probs[:, 2] - 1)
    if kind == "neg_entropy":
        p = np.clip(probs, 1e-12, 1)
        return (p * np.log(p)).sum(1)
    raise ValueError(kind)


def risk_coverage(conf: np.ndarray, correct: np.ndarray, weight: np.ndarray | None = None):
    """Accept the most confident buildings first.

    Returns (coverage, risk) arrays of length N: after accepting the top-k buildings,
    coverage = k/N and risk = weighted error among accepted. ``weight`` restricts the
    risk to a subset (e.g. weight = 1 for truly destroyed buildings, 0 otherwise).
    """
    n = len(conf)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(-conf, kind="stable")
    err = (1 - correct[order]).astype(float)
    w = np.ones(n) if weight is None else weight[order].astype(float)
    cum_w = np.cumsum(w)
    cum_err = np.cumsum(err * w)
    coverage = np.arange(1, n + 1) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = np.where(cum_w > 0, cum_err / cum_w, 0.0)
    return coverage, risk


def aurc(conf: np.ndarray, correct: np.ndarray, weight: np.ndarray | None = None) -> float:
    cov, risk = risk_coverage(conf, correct, weight)
    return float(risk.mean()) if len(risk) else float("nan")


def risk_at_coverage(conf: np.ndarray, correct: np.ndarray, coverage: float,
                     weight: np.ndarray | None = None) -> float:
    cov, risk = risk_coverage(conf, correct, weight)
    if not len(cov):
        return float("nan")
    k = max(int(np.ceil(coverage * len(cov))) - 1, 0)
    return float(risk[k])


def random_risk(correct: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Expected risk of abstaining at random: equals the full-coverage risk at any coverage."""
    w = np.ones(len(correct)) if weight is None else weight.astype(float)
    return float(((1 - correct) * w).sum() / max(w.sum(), 1e-12))


def threshold_for_coverage(conf: np.ndarray, coverage: float) -> float:
    """Confidence threshold (chosen on val) that accepts about ``coverage`` of buildings."""
    if not len(conf):
        return 0.0
    return float(np.quantile(conf, 1 - coverage))


def missed_capture(conf: np.ndarray, correct: np.ndarray, target_mask: np.ndarray, budget: float) -> float:
    """Flag the ``budget`` fraction of least-confident buildings; return the share of the
    misclassified target buildings (e.g. destroyed ones) that end up flagged.
    Random flagging catches ``budget`` of them in expectation."""
    errs = (correct == 0) & (target_mask > 0)
    if errs.sum() == 0 or len(conf) == 0:
        return float("nan")
    k = int(round(budget * len(conf)))
    flagged = np.zeros(len(conf), bool)
    flagged[np.argsort(conf, kind="stable")[:k]] = True
    return float((flagged & errs).sum() / errs.sum())


def summarize(probs: np.ndarray, y: np.ndarray, coverages=(0.8, 0.9), destroyed: int = 2) -> dict:
    conf = confidence(probs)
    correct = (probs.argmax(1) == y).astype(float)
    w_d = (y == destroyed).astype(float)
    out = {
        "n": int(len(y)),
        "accuracy": float(correct.mean()) if len(y) else float("nan"),
        "AURC": aurc(conf, correct),
        "AURC_destroyed": aurc(conf, correct, w_d) if w_d.sum() else float("nan"),
        "random_risk": random_risk(correct),
        "random_risk_destroyed": random_risk(correct, w_d) if w_d.sum() else float("nan"),
    }
    # triage rule aimed at the coordinator: abstain where P(destroyed) is closest to 0.5
    conf_d = confidence(probs, "destroyed_margin")
    out["AURC_destroyed_triage"] = aurc(conf_d, correct, w_d) if w_d.sum() else float("nan")
    for b in (0.1, 0.2, 0.3):
        out[f"missed_destroyed_caught@{int(b * 100)}"] = missed_capture(conf, correct, w_d, b)
        out[f"missed_destroyed_caught_triage@{int(b * 100)}"] = missed_capture(conf_d, correct, w_d, b)
    for c in coverages:
        out[f"risk_destroyed_triage@{int(c * 100)}"] = (
            risk_at_coverage(conf_d, correct, c, w_d) if w_d.sum() else float("nan"))
        out[f"risk@{int(c * 100)}"] = risk_at_coverage(conf, correct, c)
        out[f"risk_destroyed@{int(c * 100)}"] = risk_at_coverage(conf, correct, c, w_d) if w_d.sum() else float("nan")
    return out
