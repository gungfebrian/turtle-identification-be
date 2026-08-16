#!/usr/bin/env python3
"""Export labeled (score, hit) pairs for A CalShortlist calibrator fit.

Default protocol matches production API:
  ReunionGreen + ReunionHawksbill, bilateral only, one_per_side seed=0,
  calibration queries only, same-side gallery, flip=False query,
  XFeat on MD shortlist (MATCH_SHORTLIST_FRACTION, default 0.4).

Example:
  uv run python scripts/export_calibration_pairs.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings
from app.services.matching.fusion import shortlist_order
from app.services.ml.loader import load_models
from scripts.eval_reunion_green import (
    build_gallery,
    filter_bilateral_df,
    load_reunion_species,
    split_calibration_one_per_side,
)

DEFAULT_OUT = (
    Path(__file__).resolve().parent / "calibration_pairs" / "reunion_heads_same_side.npz"
)


def collect_same_side_pairs(
    *,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    xfeat_features,
    val_indices: np.ndarray,
    registry,
    shortlist_fraction: float,
) -> dict[str, np.ndarray]:
    identities = df["identity"].to_numpy()
    orientations = df["orientation"].to_numpy()
    md_scores: list[np.ndarray] = []
    md_hits: list[np.ndarray] = []
    xfeat_scores: list[float] = []
    xfeat_hits: list[float] = []

    for query_index in val_indices:
        query_index = int(query_index)
        row = df.iloc[query_index]
        query_path = Path(row["path"])
        query_side = str(row["orientation"])
        true_id = str(row["identity"])

        query_embedding = (
            registry.mega_descriptor.encode_path(query_path, flip=False).detach().cpu().numpy()
        )
        query_features = registry.xfeat.extract_features(query_path, flip=False)

        same_side = orientations == query_side
        same_side[query_index] = False
        candidate_indices = np.flatnonzero(same_side)
        if candidate_indices.size == 0:
            continue

        sub_embeddings = embeddings[candidate_indices]
        scores = sub_embeddings @ query_embedding.astype(np.float64)
        hits = (identities[candidate_indices] == true_id).astype(np.float64)
        md_scores.append(scores)
        md_hits.append(hits)

        shortlist_n = max(1, round(shortlist_fraction * len(candidate_indices)))
        shortlist_n = min(shortlist_n, len(candidate_indices))
        short_local, _rest = shortlist_order(scores, shortlist_n)
        for local_idx in short_local:
            global_idx = int(candidate_indices[int(local_idx)])
            count = float(
                registry.xfeat.match_count(query_features, xfeat_features[global_idx])
            )
            xfeat_scores.append(count)
            xfeat_hits.append(float(identities[global_idx] == true_id))

    return {
        "md_scores": np.concatenate(md_scores).astype(np.float64),
        "md_hits": np.concatenate(md_hits).astype(np.float64),
        "xfeat_scores": np.asarray(xfeat_scores, dtype=np.float64),
        "xfeat_hits": np.asarray(xfeat_hits, dtype=np.float64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/abui/@code/sides-matching/data/ReunionTurtles"),
        help="ReunionTurtles pack root",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output npz path",
    )
    args = parser.parse_args()

    settings = get_settings()
    frames = [
        filter_bilateral_df(load_reunion_species(args.data_dir, species))
        for species in ("Green", "Hawksbill")
    ]
    df = pd.concat(frames, ignore_index=True)
    val_idx, _test_idx = split_calibration_one_per_side(df, seed=args.seed)

    print(
        f"Export same-side calibration pairs: n={len(df)} identities={df['identity'].nunique()} "
        f"cal_queries={len(val_idx)} shortlist_fraction={settings.match_shortlist_fraction}"
    )

    t0 = time.time()
    registry = load_models(settings, include_mega_descriptor=True)
    gallery = build_gallery(df, registry, settings)
    print(f"  indexed {len(gallery.photos)} photos in {time.time() - t0:.1f}s")

    t1 = time.time()
    pairs = collect_same_side_pairs(
        df=gallery.df,
        embeddings=gallery.embeddings,
        xfeat_features=gallery.xfeat,
        val_indices=val_idx,
        registry=registry,
        shortlist_fraction=settings.match_shortlist_fraction,
    )
    print(f"  collected pairs in {time.time() - t1:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **pairs)
    print(
        f"Wrote {args.out} "
        f"(md_pairs={len(pairs['md_scores'])} xfeat_pairs={len(pairs['xfeat_scores'])})"
    )
    for stream, scores, hits in (
        ("md", pairs["md_scores"], pairs["md_hits"]),
        ("xfeat", pairs["xfeat_scores"], pairs["xfeat_hits"]),
    ):
        pos = scores[hits == 1]
        neg = scores[hits == 0]
        print(
            f"  {stream}: pos_median={np.median(pos):.4f} neg_median={np.median(neg):.4f} "
            f"pos_rate={hits.mean():.4f}"
        )


if __name__ == "__main__":
    main()
