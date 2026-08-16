"""Isotonic + PCHIP score calibration (ported from wildlife_tools)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibration:
    """Map raw scores to estimated P(same identity) via isotonic regression + PCHIP."""

    def __init__(self, *, interpolate: bool = True, strict: bool = True) -> None:
        self.calibration = IsotonicRegression(out_of_bounds="clip")
        self.spline: PchipInterpolator | None = None
        self.strict = strict
        self.interpolate = interpolate
        self.x_min: float | None = None
        self.x_max: float | None = None
        self.y_min: float | None = None
        self.y_max: float | None = None

    def fit(self, scores: np.ndarray, hits: np.ndarray) -> None:
        x = np.asarray(scores, dtype=np.float64)
        y = np.asarray(hits, dtype=np.float64)
        self.x_min = float(np.max(x))
        self.x_max = float(np.min(x))
        self.y_min = float(np.max(y))
        self.y_max = float(np.min(y))
        self.calibration.fit(x, y)

        if self.interpolate:
            bin_centers = self.calibration.f_.x
            x_new = (bin_centers[:-1] + bin_centers[1:]) / 2
            x_new = np.concatenate([x_new, [self.x_min, self.x_max]])
            x_new = np.sort(x_new)
            y_new = self.calibration.predict(x_new)
            self.spline = PchipInterpolator(x_new, y_new)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = np.asarray(scores, dtype=np.float64)
        if self.interpolate and self.spline is not None:
            y = self.spline(x)
            y = np.where(x < self.x_max, self.y_max, y)
            y = np.where(x > self.x_min, self.y_min, y)
        else:
            y = self.calibration.predict(x)
        if self.strict:
            y = y + x * np.finfo(np.float64).eps
        return y


def collect_calibration_pairs(
    similarity: np.ndarray,
    identity: np.ndarray,
    query_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten finite (query, database) pairs into scores and same-identity labels."""
    scores: list[np.ndarray] = []
    hits: list[np.ndarray] = []
    for i in query_indices:
        row = similarity[i]
        finite = np.isfinite(row)
        if not finite.any():
            continue
        js = np.flatnonzero(finite)
        scores.append(row[js].astype(np.float64, copy=False))
        hits.append((identity[i] == identity[js]).astype(np.float64))
    if not scores:
        raise ValueError("No finite pairs available for calibration fit")
    return np.concatenate(scores), np.concatenate(hits)


def fit_calibrator_bundle(
    *,
    md_scores: np.ndarray,
    md_hits: np.ndarray,
    xfeat_scores: np.ndarray,
    xfeat_hits: np.ndarray,
) -> CalibratorBundle:
    md = IsotonicCalibration()
    md.fit(md_scores, md_hits)
    xfeat = IsotonicCalibration()
    xfeat.fit(xfeat_scores, xfeat_hits)
    return CalibratorBundle(md=md, xfeat=xfeat)


class CalibratorBundle:
    """Pre-fitted MD and XFeat isotonic calibrators for A CalShortlist."""

    def __init__(self, md: IsotonicCalibration, xfeat: IsotonicCalibration) -> None:
        self.md = md
        self.xfeat = xfeat

    @classmethod
    def load(cls, directory: Path) -> CalibratorBundle | None:
        md_path = directory / "md_isotonic.pkl"
        xf_path = directory / "xfeat_isotonic.pkl"
        if not md_path.is_file() or not xf_path.is_file():
            return None
        with md_path.open("rb") as fh:
            md = pickle.load(fh)
        with xf_path.open("rb") as fh:
            xfeat = pickle.load(fh)
        return cls(md=md, xfeat=xfeat)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "md_isotonic.pkl").open("wb") as fh:
            pickle.dump(self.md, fh)
        with (directory / "xfeat_isotonic.pkl").open("wb") as fh:
            pickle.dump(self.xfeat, fh)


def calibrate_scores(calibrator: IsotonicCalibration, scores: np.ndarray) -> np.ndarray:
    out = np.full(scores.shape, -np.inf, dtype=np.float64)
    finite = np.isfinite(scores)
    if finite.any():
        out[finite] = calibrator.predict(scores[finite])
    return out
