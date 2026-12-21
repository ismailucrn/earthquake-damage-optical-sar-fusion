"""Learned abstention score (doubt model) and its analysis script, on synthetic building arrays."""
import json
import subprocess
import sys

import numpy as np

from conftest import ROOT
from gated_fusion.doubt import FEATURE_NAMES, DoubtModel, class_weights, features


def _buildings(rng, n, sar_missing_frac=0.3):
    """Intact-heavy buildings; on SAR-missing tiles the model confidently says intact for everything."""
    y = rng.choice(3, n, p=[0.8, 0.1, 0.1])
    miss = rng.random(n) < sar_missing_frac
    logits = rng.normal(0, 0.3, (n, 3))
    logits[np.arange(n), y] += 2.0
    logits[miss] = np.array([2.5, 0.0, 0.0]) + rng.normal(0, 0.1, (miss.sum(), 3))
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    sig = np.zeros((n, 6))
    sig[:, 3] = 1.5
    sig[miss, 5] = 1.0
    sig[miss, 3] = 0.0
    w = np.where(miss, 0.9, 0.5)
    return p, y, sig, w, rng.integers(50, 5000, n)


def test_features_shape_and_nan_handling():
    p = np.full((4, 3), 1 / 3)
    sig = np.full((4, 6), np.nan)
    x = features(p, sig, np.full(4, np.nan), np.ones(4))
    assert x.shape == (4, len(FEATURE_NAMES)) and np.isfinite(x).all()
    assert np.allclose(x[:, FEATURE_NAMES.index("w_opt")], 0.5)


def test_class_weights_upweight_rare_classes():
    y = np.array([0] * 8 + [1, 2])
    w = class_weights(y)
    assert abs(w.mean() - 1) < 1e-9 and w[-1] > w[0] and w[-2] == w[-1]


def test_doubt_model_finds_errors_the_top_probability_misses():
    rng = np.random.default_rng(0)
    p, y, sig, w, area = _buildings(rng, 4000)
    x = features(p, sig, w, area)
    err = (p.argmax(1) != y).astype(float)
    m = DoubtModel().fit(x, err, class_weights(y))
    pe = m.p_error(x)
    assert ((pe >= 0) & (pe <= 1)).all()
    missed = (y == 2) & (p.argmax(1) == 0)
    # flag the 20 % most doubtful: the learned score catches more missed destroyed buildings than 1 - p_max
    k = int(0.2 * len(y))
    by_doubt = np.zeros(len(y), bool)
    by_doubt[np.argsort(m.confidence(x))[:k]] = True
    by_max = np.zeros(len(y), bool)
    by_max[np.argsort(p.max(1))[:k]] = True
    assert (by_doubt & missed).sum() > (by_max & missed).sum()
    d = m.to_dict()
    assert set(d["coef_standardised"]) == set(FEATURE_NAMES)


def _save_grid(path, rng, n):
    arrays = {}
    for i, cond in enumerate(["clean", "sar_missing"]):
        p, y, sig, w, area = _buildings(rng, n, sar_missing_frac=0.0 if cond == "clean" else 1.0)
        arrays.update({f"{cond}__mean_probs": p, f"{cond}__gt": y, f"{cond}__signals": sig, f"{cond}__w_opt": w,
                       f"{cond}__area": area, f"{cond}__pred": p.argmax(1)})
    arrays["tile"] = np.zeros(n, dtype="<U4")
    np.savez_compressed(path, **arrays)


def test_doubt_analysis_script(tmp_path):
    rng = np.random.default_rng(1)
    _save_grid(tmp_path / "grid_val_buildings.npz", rng, 1500)
    _save_grid(tmp_path / "grid_test_buildings.npz", rng, 1500)
    subprocess.run([sys.executable, str(ROOT / "scripts/doubt_analysis.py"), "--run", str(tmp_path)],
                   check=True, capture_output=True, cwd=ROOT)
    out = json.loads((tmp_path / "doubt_test.json").read_text())
    assert set(out["conditions"]) == {"clean", "sar_missing"}
    s = out["summary"]
    assert set(s) == {"max_prob", "doubt", "doubt_matched"}
    c = out["conditions"]["sar_missing"]
    # matched coverage: same number of buildings flagged as the top-probability rule
    assert abs(c["doubt_matched"]["coverage"] - c["max_prob"]["coverage"]) < 1e-3
    assert c["doubt_matched"]["missed_destroyed"] <= c["max_prob"]["missed_destroyed"]
