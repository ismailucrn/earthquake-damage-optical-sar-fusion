import numpy as np

from gated_fusion.calibration import apply_temperature, ece, fit_temperature
from gated_fusion.selective import aurc, random_risk, risk_at_coverage, risk_coverage, summarize


def test_temperature_one_is_identity_and_rows_sum_to_one():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.allclose(apply_temperature(p, 1.0), p)
    assert np.allclose(apply_temperature(p, 3.0).sum(1), 1)
    assert apply_temperature(p, 3.0)[0, 0] < 0.7  # T > 1 softens


def test_ece_hand_example():
    # two buildings at conf 0.9 (one right, one wrong) -> |0.5 - 0.9| = 0.4
    p = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    y = np.array([0, 1])
    assert np.isclose(ece(p, y), 0.4)


def test_fit_temperature_softens_overconfident_model():
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.integers(0, 3, n)
    correct = rng.random(n) < 0.6  # 60 % accurate ...
    pred = np.where(correct, y, (y + 1) % 3)
    p = np.full((n, 3), 0.025)
    p[np.arange(n), pred] = 0.95  # ... but 95 % confident
    t = fit_temperature(p, y)
    assert t > 1.5
    assert ece(apply_temperature(p, t), y) < ece(p, y)


def test_risk_coverage_hand_example():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 1, 0, 0])
    cov, risk = risk_coverage(conf, correct)
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(risk, [0, 0, 1 / 3, 0.5])
    assert np.isclose(aurc(conf, correct), np.mean([0, 0, 1 / 3, 0.5]))
    assert risk_at_coverage(conf, correct, 0.5) == 0
    assert random_risk(correct) == 0.5


def test_destroyed_weighted_risk():
    conf = np.array([0.9, 0.8, 0.7])
    correct = np.array([1, 0, 1])
    w = np.array([0, 1, 1])  # buildings 2 and 3 are truly destroyed
    _, risk = risk_coverage(conf, correct, w)
    assert np.allclose(risk, [0, 1, 0.5])


def test_summarize_keys():
    p = np.array([[0.8, 0.1, 0.1], [0.2, 0.2, 0.6], [0.4, 0.5, 0.1]])
    s = summarize(p, np.array([0, 2, 0]))
    assert {"AURC", "AURC_destroyed", "risk@80", "random_risk"} <= set(s)


def test_destroyed_triage_prefers_clear_cases():
    from gated_fusion.selective import confidence
    p = np.array([[0.9, 0.05, 0.05], [0.3, 0.2, 0.5], [0.0, 0.05, 0.95]])
    c = confidence(p, "destroyed_margin")
    assert c[1] < c[0] and c[1] < c[2]
    s = summarize(p, np.array([0, 2, 2]))
    assert "AURC_destroyed_triage" in s


def test_missed_capture_hand_example():
    from gated_fusion.selective import missed_capture
    conf = np.array([0.2, 0.9, 0.3, 0.95, 0.99])
    correct = np.array([0, 0, 1, 1, 1])
    destroyed = np.array([1, 1, 0, 0, 1])  # two misclassified destroyed: idx 0 (conf .2) and 1 (conf .9)
    assert missed_capture(conf, correct, destroyed, 0.4) == 0.5  # flags idx 0 and 2
    assert missed_capture(conf, correct, destroyed, 1.0) == 1.0
