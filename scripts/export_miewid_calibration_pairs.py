#!/usr/bin/env python3
"""Export labeled pairs for MiewID → XFeat LighterGlue calibrated shortlist.

Same protocol as export_calibration_pairs.py but MiewID-msv3 shortlist
(same-side, flip=False, one_per_side seed=0, Green + Hawksbill) and
XFeat + LighterGlue match counts.

Stores md_scores/md_hits keys (MiewID cosine) for fit_calibrator_bundle reuse.

Example:
  uv run python scripts/export_miewid_calibration_pairs.py
  uv run python scripts/fit_miewid_calibrators.py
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
from app.services.ml.miewid_embedder import MiewIdEmbedder
from scripts.eval_reunion_green import (
    build_gallery,
    filter_bilateral_df,
    load_reunion_species,
    split_calibration_one_per_side,
)

DEFAULT_OUT = (
    Path(__file__).resolve().parent
    / "calibration_pairs"
    / "reunion_miewid_same_side.npz"
)


def collect_miewid_same_side_pairs(
    *,
    df,
    miewid_embeddings: np.ndarray,
    xfeat_features,
    val_indices: np.ndarray,
    registry,
    miewid: MiewIdEmbedder,
    shortlist_fraction: float,
) -> dict[str, np.ndarray]:
    identities = df["identity"].to_numpy()
    orientations = df["orientation"].to_numpy()
    global_scores: list[np.ndarray] = []
    global_hits: list[np.ndarray] = []
    xfeat_scores: list[float] = []
    xfeat_hits: list[float] = []

    for query_index in val_indices:
        query_index = int(query_index)
        row = df.iloc[query_index]
        query_path = Path(row["path"])
        query_side = str(row["orientation"])
        true_id = str(row["identity"])

        query_embedding = miewid.encode_path(query_path, flip=False).detach().cpu().numpy()
        query_features = registry.xfeat.extract_features(query_path, flip=False)

        same_side = orientations == query_side
        same_side[query_index] = False
        candidate_indices = np.flatnonzero(same_side)
        if candidate_indices.size == 0:
            continue

        scores = miewid_embeddings[candidate_indices] @ query_embedding.astype(np.float64)
        hits = (identities[candidate_indices] == true_id).astype(np.float64)
        global_scores.append(scores)
        global_hits.append(hits)

        shortlist_n = max(1, round(shortlist_fraction * len(candidate_indices)))
        shortlist_n = min(shortlist_n, len(candidate_indices))
        short_local, _rest = shortlist_order(scores, shortlist_n)
        for local_idx in short_local:
            global_idx = int(candidate_indices[int(local_idx)])
            count = float(
                registry.xfeat.match_count_lighterglue(query_features, xfeat_features[global_idx])
            )
            xfeat_scores.append(count)
            xfeat_hits.append(float(identities[global_idx] == true_id))

    return {
        "md_scores": np.concatenate(global_scores).astype(np.float64),
        "md_hits": np.concatenate(global_hits).astype(np.float64),
        "xfeat_scores": np.asarray(xfeat_scores, dtype=np.float64),
        "xfeat_hits": np.asarray(xfeat_hits, dtype=np.float64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/abui/@code/sides-matching/data/ReunionTurtles"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    settings = get_settings()
    frames = [
        filter_bilateral_df(load_reunion_species(args.data_dir, species))
        for species in ("Green", "Hawksbill")
    ]
    df = pd.concat(frames, ignore_index=True)
    val_idx, _test_idx = split_calibration_one_per_side(df, seed=args.seed)

    print(
        f"Export MiewID same-side pairs: n={len(df)} identities={df['identity'].nunique()} "
        f"cal_queries={len(val_idx)} shortlist_fraction={settings.match_shortlist_fraction}"
    )

    t0 = time.time()
    registry = load_models(settings)
    miewid = MiewIdEmbedder.load(settings)
    gallery = build_gallery(df, registry, settings)
    miewid_embeddings = np.stack(
        [
            miewid.encode_path(Path(row["path"]), flip=False).detach().cpu().numpy()
            for _, row in gallery.df.iterrows()
        ],
        axis=0,
    ).astype(np.float64)
    print(f"  indexed {len(gallery.photos)} photos in {time.time() - t0:.1f}s")

    t1 = time.time()
    pairs = collect_miewid_same_side_pairs(
        df=gallery.df,
        miewid_embeddings=miewid_embeddings,
        xfeat_features=gallery.xfeat,
        val_indices=val_idx,
        registry=registry,
        miewid=miewid,
        shortlist_fraction=settings.match_shortlist_fraction,
    )
    print(f"  collected pairs in {time.time() - t1:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **pairs)
    print(
        f"Wrote {args.out} "
        f"(miewid_pairs={len(pairs['md_scores'])} xfeat_pairs={len(pairs['xfeat_scores'])})"
    )
    for label, scores, hits in (
        ("miewid", pairs["md_scores"], pairs["md_hits"]),
        ("xfeat", pairs["xfeat_scores"], pairs["xfeat_hits"]),
    ):
        pos = scores[hits == 1]
        neg = scores[hits == 0]
        print(
            f"  {label}: pos_median={np.median(pos):.4f} neg_median={np.median(neg):.4f} "
            f"pos_rate={hits.mean():.4f}"
        )


if __name__ == "__main__":
    main()
