"""Tests for isotonic calibration and CalShortlist fusion."""

from __future__ import annotations

import numpy as np

from app.services.matching.fusion import calibrated_shortlist_fusion_row, shortlist_order
from app.services.ml.calibration import IsotonicCalibration, calibrate_scores


def test_isotonic_calibration_maps_to_unit_interval():
    scores = np.array([0.2, 0.5, 0.8, 0.3, 0.9, 0.1])
    hits = np.array([0, 1, 1, 0, 1, 0], dtype=np.float64)
    cal = IsotonicCalibration()
    cal.fit(scores, hits)
    out = cal.predict(np.array([0.25, 0.85]))
    assert np.all(out >= 0.0)
    assert np.all(out <= 1.0 + 1e-6)


def test_shortlist_order_respects_top_n():
    row = np.array([0.1, 0.9, 0.5, 0.7, 0.2])
    short, rest = shortlist_order(row, 2)
    assert short.tolist() == [1, 3]
    assert set(rest.tolist()) == {0, 2, 4}


def test_calibrated_shortlist_fusion_row_reranks_shortlist():
    md = np.array([0.1, 0.9, 0.4, 0.8, 0.2])
    cal_md = np.array([0.1, 0.7, 0.3, 0.6, 0.2])
    cal_xf = np.array([0.0, 0.2, 0.9, 0.8, 0.1])
    ranks, short, fused, _ = calibrated_shortlist_fusion_row(md, cal_md, cal_xf, top_n=3)
    assert len(short) == 3
    assert np.isfinite(ranks[short[0]])
    assert fused.shape == (3,)


def test_calibrate_scores_preserves_non_finite():
    scores = np.array([0.5, np.inf, -np.inf, 0.3])
    cal = IsotonicCalibration()
    cal.fit(np.array([0.1, 0.9]), np.array([0.0, 1.0]))
    out = calibrate_scores(cal, scores.reshape(1, -1))
    assert np.isfinite(out[0, 0])
    assert not np.isfinite(out[0, 1])
    assert not np.isfinite(out[0, 2])
