#!/usr/bin/env python3
"""Closed-set ReunionGreen benchmark using this API's MatchService pipeline.

Protocols (--protocol):

  research (default)
    Index all 200 photos. Test queries = one_per_side hold-out (100). Uses
    settings.match_query_flip and full gallery (no same-side filter).

  same-side-held-out
    Gallery = embed 1 left + 1 right per identity (calibration split).
    Query = the other left + other right photo per identity (test split).
    Same-side search only (left query -> left gallery), no flip by default.

Compare research numbers (100 test queries, opposite-side + flip):
  MD-only top-1 57%, XFeat 67%, A CalShortlist 74%.

Example:
  uv run python scripts/eval_reunion_green.py \\
    --data-dir /Users/abui/@code/sides-matching/data/ReunionTurtles

  uv run python scripts/eval_reunion_green.py --protocol same-side-held-out
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid5

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings
from app.repositories.gallery_repository import GalleryPhoto
from app.services.matching.fusion import (
    calibrated_shortlist_fusion_row,
    rank_from_shortlist,
    shortlist_order,
)
from app.services.ml.calibration import CalibratorBundle, calibrate_scores
from app.services.ml.loader import load_models
from app.services.ml.xfeat_matcher import XFeatImageFeatures

NS_REUNION = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def parse_orientation(name: str) -> str:
    stem = Path(name).stem
    side = stem.rsplit("_", 1)[-1].upper()
    if side == "L":
        return "left"
    if side == "R":
        return "right"
    raise ValueError(f"Cannot parse orientation from {name!r}")


def reunion_photo_path(data_dir: Path, species: str, photo_name: str, turtle_id: str) -> Path:
    stem = Path(photo_name).stem
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected photo name {photo_name!r}")
    year = parts[-2]
    return data_dir / species / turtle_id / year / photo_name


def reunion_green_path(data_dir: Path, photo_name: str, turtle_id: str) -> Path:
    return reunion_photo_path(data_dir, "Green", photo_name, turtle_id)


def load_reunion_species(data_dir: Path, species: str) -> pd.DataFrame:
    csv_path = data_dir / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {csv_path}")
    raw = pd.read_csv(csv_path)
    subset = raw[raw["Species"] == species].copy()
    rows: list[dict[str, object]] = []
    for _, row in subset.iterrows():
        photo_name = str(row["Photo_name"])
        identity = f"{species}:{row['Turtle_ID']}"
        path = reunion_photo_path(data_dir, species, photo_name, str(row["Turtle_ID"]))
        if not path.is_file():
            raise FileNotFoundError(f"Missing image {path}")
        rows.append(
            {
                "identity": identity,
                "orientation": parse_orientation(photo_name),
                "path": path,
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def load_reunion_green(data_dir: Path) -> pd.DataFrame:
    df = load_reunion_species(data_dir, "Green")
    # Keep bare Turtle_ID for backward compatibility in benchmarks.
    df = df.copy()
    df["identity"] = df["identity"].str.removeprefix("Green:")
    return df


def normalize_orientation_codes(orientations: list[str]) -> np.ndarray:
    codes = np.full(len(orientations), -1, dtype=np.int64)
    for idx, value in enumerate(orientations):
        text = str(value).strip().lower()
        if text in {"left", "l", "0"}:
            codes[idx] = 0
        elif text in {"right", "r", "1"}:
            codes[idx] = 1
    return codes


def filter_bilateral_df(df: pd.DataFrame) -> pd.DataFrame:
    codes = normalize_orientation_codes(df["orientation"].tolist())
    identities = df["identity"].to_numpy()
    bilateral: set[str] = set()
    for identity in pd.unique(identities):
        group_codes = codes[identities == identity]
        if (group_codes == 0).any() and (group_codes == 1).any():
            bilateral.add(str(identity))
    keep = df["identity"].isin(bilateral).to_numpy()
    return df.iloc[np.flatnonzero(keep)].reset_index(drop=True)


def split_calibration_one_per_side(df: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    codes = normalize_orientation_codes(df["orientation"].tolist())
    identities = df["identity"].to_numpy()
    rng = np.random.default_rng(seed)
    val: list[int] = []
    for identity in pd.unique(identities):
        positions = np.flatnonzero(identities == identity)
        group_codes = codes[positions]
        left_pool = positions[group_codes == 0]
        right_pool = positions[group_codes == 1]
        if left_pool.size == 0 or right_pool.size == 0:
            raise ValueError(f"Identity {identity!r} lacks left or right photos")
        val.append(int(rng.choice(left_pool)))
        val.append(int(rng.choice(right_pool)))
    val_arr = np.sort(np.asarray(val, dtype=np.int64))
    test_arr = np.setdiff1d(np.arange(len(df), dtype=np.int64), val_arr)
    return val_arr, test_arr


@dataclass(frozen=True)
class EvalGallery:
    df: pd.DataFrame
    photos: list[GalleryPhoto]
    embeddings: np.ndarray
    xfeat: list[XFeatImageFeatures]
    identity_to_uuid: dict[str, UUID]


def build_gallery(df: pd.DataFrame, registry, settings) -> EvalGallery:
    identity_to_uuid = {
        identity: uuid5(NS_REUNION, identity) for identity in df["identity"].unique()
    }
    photos: list[GalleryPhoto] = []
    embeddings: list[np.ndarray] = []
    xfeat: list[XFeatImageFeatures] = []
    for idx, row in df.iterrows():
        path = Path(row["path"])
        identity = str(row["identity"])
        turtle_id = identity_to_uuid[identity]
        photo_id = uuid5(NS_REUNION, f"{identity}:{path.name}")
        emb = registry.mega_descriptor.encode_path(path, flip=False).detach().cpu().numpy()
        feat = registry.xfeat.extract_features(path, flip=False)
        photos.append(
            GalleryPhoto(
                photo_id=photo_id,
                turtle_id=turtle_id,
                side=str(row["orientation"]),
                storage_key=str(path),
                embedding=np.asarray(emb, dtype=np.float64),
            )
        )
        embeddings.append(np.asarray(emb, dtype=np.float64))
        xfeat.append(feat)
    matrix = np.stack(embeddings, axis=0)
    return EvalGallery(
        df=df,
        photos=photos,
        embeddings=matrix,
        xfeat=xfeat,
        identity_to_uuid=identity_to_uuid,
    )


@dataclass(frozen=True)
class QueryEval:
    md_hit: bool
    xfeat_hit: bool
    cal_photo_hit: bool
    cal_ind_hit: bool


def _same_side_indices(gallery: EvalGallery, query_side: str) -> np.ndarray:
    sides = gallery.df["orientation"].to_numpy()
    return np.flatnonzero(sides == query_side)


def evaluate_query(
    *,
    gallery: EvalGallery,
    query_path: Path,
    query_side: str,
    registry,
    calibrators: CalibratorBundle,
    settings,
    same_side_only: bool = False,
    exclude_gallery_index: int | None = None,
    true_identity: str | None = None,
) -> QueryEval:
    flip = settings.match_query_flip
    query_embedding = (
        registry.mega_descriptor.encode_path(query_path, flip=flip).detach().cpu().numpy()
    )

    if same_side_only:
        candidate_indices = _same_side_indices(gallery, query_side)
    else:
        candidate_indices = np.arange(len(gallery.photos), dtype=np.int64)

    if exclude_gallery_index is not None:
        candidate_indices = candidate_indices[candidate_indices != exclude_gallery_index]

    sub_embeddings = gallery.embeddings[candidate_indices]
    md_scores = sub_embeddings @ query_embedding.astype(np.float64)
    index_map = {local: int(global_idx) for local, global_idx in enumerate(candidate_indices)}

    n_gallery = len(candidate_indices)
    shortlist_n = max(1, round(settings.match_shortlist_fraction * n_gallery))
    shortlist_n = min(shortlist_n, n_gallery)

    md_row = md_scores.reshape(1, -1)
    xfeat_row = np.full((1, n_gallery), -np.inf, dtype=np.float64)
    query_features = registry.xfeat.extract_features(query_path, flip=flip)
    short_indices, rest = shortlist_order(md_row[0], shortlist_n)
    for local_idx in short_indices:
        global_idx = index_map[int(local_idx)]
        xfeat_row[0, int(local_idx)] = float(
            registry.xfeat.match_count(query_features, gallery.xfeat[global_idx])
        )

    identities = gallery.df["identity"].to_numpy()
    if true_identity is None:
        raise ValueError("true_identity is required")
    true_id = true_identity

    md_order = np.argsort(-md_scores)[:1]
    md_hit = bool(np.any(identities[[index_map[int(i)] for i in md_order]] == true_id))

    cascade_rank = rank_from_shortlist(
        md_row,
        xfeat_row[0, short_indices],
        short_indices,
        rest,
        0,
    )
    cascade_order = np.argsort(-cascade_rank)[:1]
    xfeat_hit = bool(
        np.any(identities[[index_map[int(i)] for i in cascade_order]] == true_id)
    )

    cal_md = calibrate_scores(calibrators.md, md_row)
    cal_xfeat = calibrate_scores(calibrators.xfeat, xfeat_row)
    cal_rank, short, fused_short, _rest = calibrated_shortlist_fusion_row(
        md_row[0],
        cal_md[0],
        cal_xfeat[0],
        shortlist_n,
    )
    cal_order = np.argsort(-cal_rank)[:1]
    cal_photo_hit = bool(
        np.any(identities[[index_map[int(i)] for i in cal_order]] == true_id)
    )

    by_individual: dict[UUID, tuple[float, float]] = {}
    for local_i, local_idx in enumerate(short):
        global_idx = index_map[int(local_idx)]
        photo = gallery.photos[global_idx]
        fused = float(fused_short[local_i])
        md = float(md_row[0, int(local_idx)])
        existing = by_individual.get(photo.turtle_id)
        if existing is None or fused > existing[0]:
            by_individual[photo.turtle_id] = (fused, md)
    ranked = sorted(by_individual.items(), key=lambda item: (-item[1][0], -item[1][1]))
    true_uuid = gallery.identity_to_uuid[str(true_id)]
    cal_ind_hit = bool(ranked and ranked[0][0] == true_uuid)

    return QueryEval(
        md_hit=md_hit,
        xfeat_hit=xfeat_hit,
        cal_photo_hit=cal_photo_hit,
        cal_ind_hit=cal_ind_hit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/abui/@code/sides-matching/data/ReunionTurtles"),
        help="ReunionTurtles pack root (contains data.csv and Green/)",
    )
    parser.add_argument(
        "--protocol",
        choices=("research", "same-side-held-out"),
        default="research",
        help="research = full gallery; same-side-held-out = embed val L+R, query test L+R",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    settings = get_settings()
    calibrators = CalibratorBundle.load(Path(settings.calibrator_dir))
    if calibrators is None:
        raise SystemExit(
            f"Calibrators missing in {settings.calibrator_dir}; "
            "run scripts/fit_default_calibrators.py"
        )

    df = filter_bilateral_df(load_reunion_green(args.data_dir))
    val_idx, test_idx = split_calibration_one_per_side(df, seed=args.seed)
    same_side = args.protocol == "same-side-held-out"
    if same_side:
        gallery_df = df.iloc[val_idx].reset_index(drop=True)
        gallery_n = len(gallery_df)
    else:
        gallery_df = df
        gallery_n = len(df)
    shortlist_n = max(1, round(settings.match_shortlist_fraction * gallery_n))

    print(
        f"ReunionGreen protocol={args.protocol} identities={df['identity'].nunique()} "
        f"flip={settings.match_query_flip} gallery_n={gallery_n} "
        f"shortlist_n={shortlist_n} seed={args.seed}"
    )
    print(f"  gallery photos={gallery_n} test queries={len(test_idx)}")
    if same_side:
        print("  same-side: left query -> left gallery only, right -> right")

    t0 = time.time()
    print("Loading models and indexing gallery (MD + XFeat)...")
    registry = load_models(settings, include_mega_descriptor=True)
    gallery = build_gallery(gallery_df, registry, settings)
    print(f"  indexed {len(gallery.photos)} photos in {time.time() - t0:.1f}s")

    md_hits = np.zeros(len(test_idx), dtype=bool)
    xfeat_hits = np.zeros(len(test_idx), dtype=bool)
    cal_photo_hits = np.zeros(len(test_idx), dtype=bool)
    cal_ind_hits = np.zeros(len(test_idx), dtype=bool)

    t1 = time.time()
    for i, query_index in enumerate(test_idx):
        row = df.iloc[int(query_index)]
        exclude_index = None
        if not same_side:
            # Map global query index into full-gallery row when gallery == all photos.
            exclude_index = int(query_index)
        result = evaluate_query(
            gallery=gallery,
            query_path=Path(row["path"]),
            query_side=str(row["orientation"]),
            registry=registry,
            calibrators=calibrators,
            settings=settings,
            same_side_only=same_side,
            exclude_gallery_index=exclude_index,
            true_identity=str(row["identity"]),
        )
        md_hits[i] = result.md_hit
        xfeat_hits[i] = result.xfeat_hit
        cal_photo_hits[i] = result.cal_photo_hit
        cal_ind_hits[i] = result.cal_ind_hit
        if (i + 1) % 10 == 0 or i + 1 == len(test_idx):
            print(f"  queries {i + 1}/{len(test_idx)}", flush=True)

    md_top1 = float(md_hits.mean())
    xfeat_top1 = float(xfeat_hits.mean())
    cal_photo_top1 = float(cal_photo_hits.mean())
    cal_ind_top1 = float(cal_ind_hits.mean())
    elapsed = time.time() - t1

    print(f"\n=== {args.protocol} on ReunionGreen (test n={len(test_idx)}) ===")
    print(f"  MegaDescriptor photo top-1:        {md_top1:.3f}")
    print(f"  MD→XFeat cascade photo top-1:      {xfeat_top1:.3f}")
    print(f"  A CalShortlist photo top-1:        {cal_photo_top1:.3f}")
    print(f"  A CalShortlist individual top-1:   {cal_ind_top1:.3f}  (MatchService)")
    print(f"  query time: {elapsed:.1f}s ({elapsed / len(test_idx):.2f}s/query)")
    if args.protocol == "research":
        print("\n=== sides-matching reference (opposite-side + flip) ===")
        print("  MegaDescriptor top-1:             0.570")
        print("  MD→XFeat N=80 top-1:              0.670")
        print("  A CalShortlist top-1:             0.740")


if __name__ == "__main__":
    main()
