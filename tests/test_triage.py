import numpy as np
import pytest

from gated_fusion.triage import (CATEGORIES, REASONS, abstention_reasons, block_priority, destroyed_recall_at_blocks,
                                 error_categories, error_table, fit_reason_thresholds)


def _clean_signals(n=200, seed=0):
    r = np.random.default_rng(seed)
    return np.stack([r.uniform(0.3, 0.5, n), r.uniform(0.4, 0.6, n), r.uniform(0, 0.1, n),
                     r.uniform(2.0, 3.0, n), np.zeros(n), np.zeros(n)], 1)


def test_reasons_follow_rules():
    thr = fit_reason_thresholds(_clean_signals())
    normal = [0.4, 0.5, 0.05, 2.5, 0, 0]
    rows = np.array([
        [0, 0, 0, 0, 0, 1],          # SAR missing wins over everything
        [0, 0, 0, 2.5, 1, 0],        # optical missing
        [0.05, 0.5, 0.8, 2.5, 0, 0],  # peak moved away from zero shift
        [0.4, 0.5, 0.05, 0.5, 0, 0],  # low ENL
        [0.4, 0.05, 0.05, 2.5, 0, 0],  # low correlation everywhere
        normal,
    ], dtype=float)
    got = [REASONS[i] for i in abstention_reasons(rows, thr)]
    assert got == ["sar_missing", "optical_missing", "misalignment", "high_speckle", "optical_conflict",
                   "model_uncertain"]


def test_fit_thresholds_rejects_empty():
    with pytest.raises(ValueError):
        fit_reason_thresholds(np.full((3, 6), np.nan))


def test_error_categories_and_table():
    gt = np.array([0, 0, 1, 2, 2, 1])
    pred = np.array([0, 2, 0, 0, 1, 1])
    cat = [CATEGORIES[i] for i in error_categories(gt, pred)]
    assert cat == ["correct", "false_alarm", "missed_damaged", "missed_destroyed", "severity_confusion", "correct"]
    tab = error_table(gt, pred, np.array([0, 1, 0, 1, 0, 0], bool))
    assert tab["abstained"]["missed_destroyed"] == 1 and tab["abstained"]["false_alarm"] == 1
    assert tab["accepted"]["correct"] == 2 and sum(tab["accepted"].values()) + sum(tab["abstained"].values()) == 6


def test_block_priority_ranks_by_destroyed_area():
    tile = np.array(["a", "a", "a", "b"])
    cy = np.array([10, 20, 600, 10])
    cx = np.array([10, 30, 600, 10])
    pd = np.array([0.9, 0.8, 0.1, 0.5])
    area = np.array([100, 100, 100, 50])
    gt = np.array([2, 2, 0, 2])
    rows = block_priority(tile, cy, cx, pd, area, block_px=256, gt=gt)
    assert [(r["tile"], r["block_y"], r["block_x"]) for r in rows] == [("a", 0, 0), ("b", 0, 0), ("a", 2, 2)]
    assert rows[0]["score"] == pytest.approx(170) and rows[0]["expected_destroyed"] == pytest.approx(1.7)
    assert rows[0]["n_buildings"] == 2 and rows[0]["true_destroyed"] == 2
    rec = destroyed_recall_at_blocks(rows, fractions=(0.33, 1.0))
    assert rec["destroyed_in_top33pct_blocks"] == pytest.approx(2 / 3)
    assert rec["destroyed_in_top100pct_blocks"] == pytest.approx(1.0)
