#!/usr/bin/env python3
"""Fit development calibrators for A CalShortlist (synthetic score distributions).

Production should refit from a labeled calibration pool — see sides-matching
docs/production-calibrator-refit.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.services.ml.calibration import CalibratorBundle, IsotonicCalibration


def _synthetic_pairs(
    *,
    n_pos: int,
    n_neg: int,
    pos_range: tuple[float, float],
    neg_range: tuple[float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_scores = rng.uniform(pos_range[0], pos_range[1], size=n_pos)
    neg_scores = rng.uniform(neg_range[0], neg_range[1], size=n_neg)
    scores = np.concatenate([pos_scores, neg_scores])
    hits = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    return scores, hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(get_settings().calibrator_dir),
        help="Directory for md_isotonic.pkl and xfeat_isotonic.pkl",
    )
    args = parser.parse_args()

    md = IsotonicCalibration()
    md.fit(*_synthetic_pairs(n_pos=500, n_neg=2000, pos_range=(0.55, 0.99), neg_range=(-0.2, 0.75), seed=0))

    xfeat = IsotonicCalibration()
    xfeat.fit(
        *_synthetic_pairs(n_pos=500, n_neg=2000, pos_range=(15.0, 120.0), neg_range=(0.0, 40.0), seed=1)
    )

    CalibratorBundle(md=md, xfeat=xfeat).save(args.out)
    print(f"Wrote calibrators to {args.out}")


if __name__ == "__main__":
    main()
