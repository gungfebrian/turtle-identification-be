#!/usr/bin/env python3
"""Fit A CalShortlist calibrators from labeled Reunion same-side pairs.

Uses ReunionGreen + ReunionHawksbill, one_per_side seed=0, same-side gallery,
flip=False query, XFeat on MD shortlist at 512×512. Rebuild pairs with:

  uv run python scripts/export_calibration_pairs.py

Fits isotonic+PCHIP on all finite pairs (Combined._fit_calibrators).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings
from app.services.ml.calibration import fit_calibrator_bundle

DEFAULT_PAIRS = (
    Path(__file__).resolve().parent / "calibration_pairs" / "reunion_heads_same_side.npz"
)


def load_research_pairs(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    required = {"md_scores", "md_hits", "xfeat_scores", "xfeat_hits"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} missing keys: {sorted(missing)}")
    return {key: np.asarray(data[key], dtype=np.float64) for key in required}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=DEFAULT_PAIRS,
        help="npz with md_scores/md_hits/xfeat_scores/xfeat_hits",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(get_settings().calibrator_dir),
        help="Directory for md_isotonic.pkl and xfeat_isotonic.pkl",
    )
    args = parser.parse_args()

    pairs = load_research_pairs(args.pairs)
    bundle = fit_calibrator_bundle(
        md_scores=pairs["md_scores"],
        md_hits=pairs["md_hits"],
        xfeat_scores=pairs["xfeat_scores"],
        xfeat_hits=pairs["xfeat_hits"],
    )
    bundle.save(args.out)
    print(
        f"Wrote calibrators to {args.out} "
        f"(md_pairs={len(pairs['md_scores'])} xfeat_pairs={len(pairs['xfeat_scores'])} "
        f"from {args.pairs.name})"
    )


if __name__ == "__main__":
    main()
