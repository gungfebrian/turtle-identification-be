#!/usr/bin/env python3
"""Fit MiewID + XFeat calibrated shortlist calibrators.

Rebuild pairs:
  uv run python scripts/export_miewid_calibration_pairs.py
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


def load_research_pairs(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    required = {"md_scores", "md_hits", "xfeat_scores", "xfeat_hits"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} missing keys: {sorted(missing)}")
    return {key: np.asarray(data[key], dtype=np.float64) for key in required}

DEFAULT_PAIRS = (
    Path(__file__).resolve().parent / "calibration_pairs" / "reunion_miewid_same_side.npz"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(get_settings().calibrator_dir),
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
        f"Wrote MiewID calibrators to {args.out} "
        f"(miewid_pairs={len(pairs['md_scores'])} xfeat_pairs={len(pairs['xfeat_scores'])})"
    )


if __name__ == "__main__":
    main()
