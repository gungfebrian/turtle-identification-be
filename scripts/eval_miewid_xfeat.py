#!/usr/bin/env python3
"""Compare MegaDescriptor vs MiewID (+ XFeat / CalShortlist) on benchmark datasets.

Default protocol: same-side-held-out (embed val L+R, query test L+R, flip=False).

Example:
  uv run python scripts/eval_miewid_xfeat.py \\
    --datasets ReunionHawksbill Amvrakikos Zakynthos \\
    --data-dir /Users/abui/@code/sides-matching/data
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import get_settings
from app.services.matching.fusion import (
    calibrated_shortlist_fusion_row,
    dual_query_prediction,
    rank_from_shortlist,
    rival_margin_share,
    shortlist_order,
    unique_topk_overlap,
    dual_list_prediction,
)
from app.services.ml.calibration import CalibratorBundle, calibrate_scores, fit_calibrator_bundle
from app.services.ml.loader import load_models
from app.services.ml.miewid_embedder import MiewIdEmbedder
from scripts.benchmark_comparison_log import ComparisonPick, log_sample_comparisons
from scripts.benchmark_datasets import DATASET_DIRS, load_benchmark_dataset, row_bbox
from scripts.eval_reunion_green import (
    EvalGallery,
    split_calibration_one_per_side,
)


@dataclass(frozen=True)
class MiewIdGallery:
    base: EvalGallery
    miewid_embeddings: np.ndarray


@dataclass(frozen=True)
class BenchmarkResult:
    dataset: str
    n_test: int
    hits: dict[str, float]


def build_miewid_gallery(
    base: EvalGallery,
    miewid: MiewIdEmbedder,
    *,
    use_bbox: bool,
) -> MiewIdGallery:
    vectors: list[np.ndarray] = []
    for _, row in base.df.iterrows():
        path = Path(row["path"])
        bbox = row_bbox(row, use_bbox=use_bbox)
        emb = miewid.encode_path(path, flip=False, bbox=bbox).detach().cpu().numpy()
        vectors.append(np.asarray(emb, dtype=np.float64))
    return MiewIdGallery(base=base, miewid_embeddings=np.stack(vectors, axis=0))


def build_benchmark_gallery(
    gallery_df: pd.DataFrame,
    registry,
    settings,
    *,
    use_bbox: bool,
    skip_md: bool = False,
) -> EvalGallery:
    from scripts.eval_reunion_green import NS_REUNION, build_gallery as _build

    if skip_md:
        from uuid import uuid5

        from app.repositories.gallery_repository import GalleryPhoto

        identity_to_uuid = {
            identity: uuid5(NS_REUNION, str(identity))
            for identity in gallery_df["identity"].unique()
        }
        photos: list[GalleryPhoto] = []
        xfeat = []
        for _, row in gallery_df.iterrows():
            path = Path(row["path"])
            bbox = row_bbox(row, use_bbox=use_bbox)
            identity = str(row["identity"])
            turtle_id = identity_to_uuid[identity]
            photo_id = uuid5(NS_REUNION, f"{identity}:{path.name}")
            feat = registry.xfeat.extract_features(path, flip=False, bbox=bbox)
            photos.append(
                GalleryPhoto(
                    photo_id=photo_id,
                    turtle_id=turtle_id,
                    side=str(row["orientation"]),
                    storage_key=str(path),
                    embedding=np.zeros(1, dtype=np.float64),
                )
            )
            xfeat.append(feat)
        return EvalGallery(
            df=gallery_df,
            photos=photos,
            embeddings=np.zeros((len(photos), 1), dtype=np.float64),
            xfeat=xfeat,
            identity_to_uuid=identity_to_uuid,
        )

    if not use_bbox or "bbox" not in gallery_df.columns:
        return _build(gallery_df, registry, settings)

    from uuid import uuid5

    from app.repositories.gallery_repository import GalleryPhoto

    identity_to_uuid = {
        identity: uuid5(NS_REUNION, str(identity)) for identity in gallery_df["identity"].unique()
    }
    photos: list[GalleryPhoto] = []
    embeddings: list[np.ndarray] = []
    xfeat = []
    for _, row in gallery_df.iterrows():
        path = Path(row["path"])
        bbox = row_bbox(row, use_bbox=True)
        identity = str(row["identity"])
        turtle_id = identity_to_uuid[identity]
        photo_id = uuid5(NS_REUNION, f"{identity}:{path.name}")
        emb = registry.mega_descriptor.encode_path(path, flip=False, bbox=bbox).detach().cpu().numpy()
        feat = registry.xfeat.extract_features(path, flip=False, bbox=bbox)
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
    return EvalGallery(
        df=gallery_df,
        photos=photos,
        embeddings=np.stack(embeddings, axis=0),
        xfeat=xfeat,
        identity_to_uuid=identity_to_uuid,
    )


def _same_side_indices(df: pd.DataFrame, query_side: str) -> np.ndarray:
    return np.flatnonzero(df["orientation"].to_numpy() == query_side)


def topk_hit(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    identities: np.ndarray,
    true_id: str,
    *,
    k: int = 1,
) -> bool:
    order = np.argsort(-scores)[: max(1, k)]
    picked = candidate_indices[order]
    return bool(np.any(identities[picked] == true_id))


def identity_in_topk(ranked_identities: list[str], true_id: str, *, k: int) -> bool:
    return true_id in ranked_identities[: max(0, k)]


@dataclass(frozen=True)
class DualQueryRecord:
    true_identity: str
    side: str
    top_identity: str
    confidence: float
    ranked_identities: tuple[str, ...] = ()


def _normalize_side(side: str) -> str:
    text = str(side).strip().lower()
    if text in {"left", "l", "0"}:
        return "left"
    if text in {"right", "r", "1"}:
        return "right"
    return text


def pair_left_right_queries(
    records: list[DualQueryRecord],
) -> list[tuple[DualQueryRecord, DualQueryRecord]]:
    by_id: dict[str, dict[str, DualQueryRecord]] = {}
    for rec in records:
        side = _normalize_side(rec.side)
        by_id.setdefault(rec.true_identity, {})[side] = rec
    pairs: list[tuple[DualQueryRecord, DualQueryRecord]] = []
    for sides in by_id.values():
        left = sides.get("left")
        right = sides.get("right")
        if left is not None and right is not None:
            pairs.append((left, right))
    return pairs


def score_dual_pairs(
    pairs: list[tuple[DualQueryRecord, DualQueryRecord]],
) -> dict[str, float]:
    n = len(pairs)
    empty = {
        "n_pairs": 0.0,
        "agree_rate": 0.0,
        "agree_only_top1": 0.0,
        "fallback_top1": 0.0,
        "single_mean_top1": 0.0,
        "unique_top5_rate": 0.0,
        "unique_top5_top1": 0.0,
        "list_pred_top1": 0.0,
    }
    if n == 0:
        return empty

    agree = 0
    agree_only_hits = 0
    fallback_hits = 0
    unique_top5 = 0
    unique_top5_hits = 0
    list_pred_hits = 0
    single_hits = 0.0
    for left, right in pairs:
        true_id = left.true_identity
        left_hit = float(left.top_identity == true_id)
        right_hit = float(right.top_identity == true_id)
        single_hits += 0.5 * (left_hit + right_hit)
        predicted, agreed, _conf = dual_query_prediction(
            left.top_identity,
            left.confidence,
            right.top_identity,
            right.confidence,
        )
        fallback_hit = predicted == true_id
        if agreed:
            agree += 1
            if fallback_hit:
                agree_only_hits += 1
        if fallback_hit:
            fallback_hits += 1
        ranked_left = left.ranked_identities or (left.top_identity,)
        ranked_right = right.ranked_identities or (right.top_identity,)
        overlap = unique_topk_overlap(list(ranked_left), list(ranked_right), k=5)
        if overlap is not None:
            unique_top5 += 1
            if overlap == true_id:
                unique_top5_hits += 1
        picked = dual_list_prediction(list(ranked_left), list(ranked_right), k=5)
        if picked == true_id:
            list_pred_hits += 1
    return {
        "n_pairs": float(n),
        "agree_rate": agree / n,
        "agree_only_top1": agree_only_hits / n,
        "fallback_top1": fallback_hits / n,
        "single_mean_top1": single_hits / n,
        "unique_top5_rate": unique_top5 / n,
        "unique_top5_top1": unique_top5_hits / n,
        "list_pred_top1": list_pred_hits / n,
    }


def dual_pair_cases(
    pairs: list[tuple[DualQueryRecord, DualQueryRecord]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for left, right in sorted(pairs, key=lambda item: item[0].true_identity):
        true_id = left.true_identity
        ranked_left = list(left.ranked_identities or (left.top_identity,))
        ranked_right = list(right.ranked_identities or (right.top_identity,))
        overlap = unique_topk_overlap(ranked_left, ranked_right, k=5)
        fallback, agreed, _conf = dual_query_prediction(
            left.top_identity,
            left.confidence,
            right.top_identity,
            right.confidence,
        )
        if agreed:
            kind = "agree"
        elif overlap == true_id:
            kind = "disagree_unique_hit"
        elif overlap is not None:
            kind = "disagree_unique_miss"
        elif fallback == true_id:
            kind = "disagree_fallback_hit"
        else:
            kind = "disagree_miss"
        rows.append(
            {
                "true": true_id,
                "left": left.top_identity,
                "right": right.top_identity,
                "unique": overlap,
                "fallback": fallback,
                "agreed": agreed,
                "kind": kind,
                "left_top5": tuple(ranked_left[:5]),
                "right_top5": tuple(ranked_right[:5]),
            }
        )
    return rows


def _top1_hit(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    identities: np.ndarray,
    true_id: str,
) -> bool:
    return topk_hit(scores, candidate_indices, identities, true_id, k=1)


def _cascade_top1(
    global_row: np.ndarray,
    xfeat_row: np.ndarray,
    candidate_indices: np.ndarray,
    identities: np.ndarray,
    true_id: str,
    shortlist_n: int,
) -> bool:
    short, rest = shortlist_order(global_row, shortlist_n)
    cascade_rank = rank_from_shortlist(
        global_row.reshape(1, -1),
        xfeat_row[short],
        short,
        rest,
        0,
    )
    order = np.argsort(-cascade_rank)[:1]
    picked = candidate_indices[order]
    return bool(np.any(identities[picked] == true_id))


@dataclass(frozen=True)
class LocalScorePair:
    mnn: float
    lg: float
    hit: bool


@dataclass(frozen=True)
class QueryCalRows:
    global_scores: np.ndarray
    global_hits: np.ndarray
    mnn_scores: np.ndarray
    mnn_hits: np.ndarray
    lg_scores: np.ndarray
    lg_hits: np.ndarray


def concat_fit_arrays(
    rows: list[QueryCalRows],
    *,
    skip: int,
    local: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if local not in {"mnn", "lg"}:
        raise ValueError(f"local must be 'mnn' or 'lg', got {local!r}")
    md_scores: list[np.ndarray] = []
    md_hits: list[np.ndarray] = []
    local_scores: list[np.ndarray] = []
    local_hits: list[np.ndarray] = []
    for index, row in enumerate(rows):
        if index == skip:
            continue
        md_scores.append(row.global_scores)
        md_hits.append(row.global_hits)
        if local == "mnn":
            local_scores.append(row.mnn_scores)
            local_hits.append(row.mnn_hits)
        else:
            local_scores.append(row.lg_scores)
            local_hits.append(row.lg_hits)
    return (
        np.concatenate(md_scores),
        np.concatenate(md_hits),
        np.concatenate(local_scores),
        np.concatenate(local_hits),
    )


@dataclass(frozen=True)
class QueryEvalResult:
    hits: dict[str, bool]
    pick: ComparisonPick
    local_pairs: tuple[LocalScorePair, ...] = ()


def summarize_local_scores(pairs: list[LocalScorePair]) -> dict[str, float]:
    if not pairs:
        return {
            "n": 0.0,
            "pos_rate": 0.0,
            "mnn_pos_median": float("nan"),
            "mnn_neg_median": float("nan"),
            "lg_pos_median": float("nan"),
            "lg_neg_median": float("nan"),
            "corr": float("nan"),
        }
    mnn = np.array([pair.mnn for pair in pairs], dtype=np.float64)
    lg = np.array([pair.lg for pair in pairs], dtype=np.float64)
    hits = np.array([pair.hit for pair in pairs], dtype=bool)
    pos = hits
    neg = ~hits
    corr = float("nan")
    if len(pairs) >= 2 and np.std(mnn) > 0 and np.std(lg) > 0:
        corr = float(np.corrcoef(mnn, lg)[0, 1])
    return {
        "n": float(len(pairs)),
        "pos_rate": float(hits.mean()),
        "mnn_pos_median": float(np.median(mnn[pos])) if np.any(pos) else float("nan"),
        "mnn_neg_median": float(np.median(mnn[neg])) if np.any(neg) else float("nan"),
        "lg_pos_median": float(np.median(lg[pos])) if np.any(pos) else float("nan"),
        "lg_neg_median": float(np.median(lg[neg])) if np.any(neg) else float("nan"),
        "corr": corr,
    }


def _true_gallery_row(
    gallery_df: pd.DataFrame,
    true_identity: str,
    query_side: str,
) -> pd.Series | None:
    mask = (gallery_df["identity"].astype(str) == true_identity) & (
        gallery_df["orientation"].astype(str) == query_side
    )
    indices = np.flatnonzero(mask.to_numpy())
    if indices.size == 0:
        return None
    return gallery_df.iloc[int(indices[0])]


def _cal_shortlist_rank(
    global_row: np.ndarray,
    xfeat_row: np.ndarray,
    candidate_indices: np.ndarray,
    identities: np.ndarray,
    identity_to_uuid: dict[str, UUID],
    true_identity: str,
    shortlist_n: int,
    calibrators: CalibratorBundle,
) -> tuple[bool, str, int, float, float, float, list[str], float]:
    row = global_row.reshape(1, -1)
    xf = xfeat_row.reshape(1, -1)
    cal_global = calibrate_scores(calibrators.md, row)
    cal_xfeat = calibrate_scores(calibrators.xfeat, xf)
    _cal_rank, short, fused_short, _rest = calibrated_shortlist_fusion_row(
        row[0],
        cal_global[0],
        cal_xfeat[0],
        shortlist_n,
    )

    uuid_to_identity = {v: k for k, v in identity_to_uuid.items()}
    by_individual: dict[UUID, tuple[float, float, int, float]] = {}
    for local_i, local_idx in enumerate(short):
        global_idx = int(candidate_indices[int(local_idx)])
        identity = str(identities[global_idx])
        turtle_id = identity_to_uuid[identity]
        fused = float(fused_short[local_i])
        global_score = float(row[0, int(local_idx)])
        xfeat_count = float(xfeat_row[int(local_idx)])
        existing = by_individual.get(turtle_id)
        if existing is None or fused > existing[0]:
            by_individual[turtle_id] = (fused, global_score, global_idx, xfeat_count)

    ranked = sorted(by_individual.items(), key=lambda item: (-item[1][0], -item[1][1]))
    ranked_identities = [uuid_to_identity[uid] for uid, _ in ranked]
    if not ranked:
        return False, "", -1, 0.0, 0.0, 0.0, [], 0.0

    top_uuid, (fused, miewid_score, global_idx, xfeat_count) = ranked[0]
    top_identity = uuid_to_identity[top_uuid]
    hit = top_uuid == identity_to_uuid[true_identity]
    shares = rival_margin_share(np.array([item[1][0] for item in ranked], dtype=np.float64))
    confidence = float(shares[0]) if shares.size else 0.0
    return hit, top_identity, global_idx, fused, miewid_score, xfeat_count, ranked_identities, confidence


@dataclass(frozen=True)
class QueryMatchState:
    cal_rows: QueryCalRows
    miewid_scores: np.ndarray
    mnn_row: np.ndarray
    lg_row: np.ndarray
    candidate_indices: np.ndarray
    true_identity: str
    shortlist_n: int


def evaluate_miewid_local_query(
    *,
    gallery: MiewIdGallery,
    miewid: MiewIdEmbedder,
    query_path: Path,
    query_side: str,
    true_identity: str,
    query_bbox: list[float] | None,
    registry,
    shortlist_fraction: float,
    score_mnn: bool = True,
) -> QueryMatchState:
    """MiewID shortlist + XFeat MNN and/or LighterGlue counts (no MegaDescriptor)."""
    base = gallery.base
    identities = base.df["identity"].to_numpy()
    query_miewid = miewid.encode_path(query_path, flip=False, bbox=query_bbox).detach().cpu().numpy()
    query_features = registry.xfeat.extract_features(query_path, flip=False, bbox=query_bbox)
    candidate_indices = _same_side_indices(base.df, query_side)
    miewid_scores = gallery.miewid_embeddings[candidate_indices] @ query_miewid.astype(
        np.float64
    )
    n_gallery = len(candidate_indices)
    shortlist_n = min(n_gallery, max(1, round(shortlist_fraction * n_gallery)))

    mnn_row = np.full(n_gallery, -np.inf, dtype=np.float64)
    lg_row = np.full(n_gallery, -np.inf, dtype=np.float64)
    mnn_scores: list[float] = []
    mnn_hits: list[float] = []
    lg_scores: list[float] = []
    lg_hits: list[float] = []
    for local_idx in shortlist_order(miewid_scores, shortlist_n)[0]:
        global_idx = int(candidate_indices[int(local_idx)])
        gallery_feat = base.xfeat[global_idx]
        hit = float(str(identities[global_idx]) == true_identity)
        lg_count = float(registry.xfeat.match_count_lighterglue(query_features, gallery_feat))
        lg_row[int(local_idx)] = lg_count
        lg_scores.append(lg_count)
        lg_hits.append(hit)
        if score_mnn:
            mnn_count = float(registry.xfeat.match_count(query_features, gallery_feat))
            mnn_row[int(local_idx)] = mnn_count
            mnn_scores.append(mnn_count)
            mnn_hits.append(hit)

    global_hits = (identities[candidate_indices].astype(str) == true_identity).astype(np.float64)
    return QueryMatchState(
        cal_rows=QueryCalRows(
            global_scores=miewid_scores.astype(np.float64, copy=False),
            global_hits=global_hits,
            mnn_scores=np.asarray(mnn_scores, dtype=np.float64),
            mnn_hits=np.asarray(mnn_hits, dtype=np.float64),
            lg_scores=np.asarray(lg_scores, dtype=np.float64),
            lg_hits=np.asarray(lg_hits, dtype=np.float64),
        ),
        miewid_scores=miewid_scores,
        mnn_row=mnn_row,
        lg_row=lg_row,
        candidate_indices=candidate_indices,
        true_identity=true_identity,
        shortlist_n=shortlist_n,
    )


def evaluate_query(
    *,
    gallery: MiewIdGallery,
    miewid: MiewIdEmbedder,
    query_path: Path,
    query_side: str,
    true_identity: str,
    query_bbox: list[float] | None,
    registry,
    shortlist_fraction: float,
    miewid_calibrators: CalibratorBundle,
    gallery_df: pd.DataFrame,
    use_bbox: bool,
    use_lighterglue: bool = False,
) -> QueryEvalResult:
    base = gallery.base
    identities = base.df["identity"].to_numpy()

    query_md = (
        registry.mega_descriptor.encode_path(query_path, flip=False, bbox=query_bbox)
        .detach()
        .cpu()
        .numpy()
    )
    query_miewid = miewid.encode_path(query_path, flip=False, bbox=query_bbox).detach().cpu().numpy()
    query_features = registry.xfeat.extract_features(query_path, flip=False, bbox=query_bbox)

    candidate_indices = _same_side_indices(base.df, query_side)
    md_scores = base.embeddings[candidate_indices] @ query_md.astype(np.float64)
    miewid_scores = gallery.miewid_embeddings[candidate_indices] @ query_miewid.astype(
        np.float64
    )

    n_gallery = len(candidate_indices)
    shortlist_n = max(1, round(shortlist_fraction * n_gallery))
    shortlist_n = min(shortlist_n, n_gallery)

    md_xfeat_row = np.full(n_gallery, -np.inf, dtype=np.float64)
    for local_idx in shortlist_order(md_scores, shortlist_n)[0]:
        global_idx = int(candidate_indices[int(local_idx)])
        md_xfeat_row[int(local_idx)] = float(
            registry.xfeat.match_count(query_features, base.xfeat[global_idx])
        )

    miewid_xfeat_row = np.full(n_gallery, -np.inf, dtype=np.float64)
    miewid_lg_row = np.full(n_gallery, -np.inf, dtype=np.float64)
    local_pairs: list[LocalScorePair] = []
    for local_idx in shortlist_order(miewid_scores, shortlist_n)[0]:
        global_idx = int(candidate_indices[int(local_idx)])
        gallery_feat = base.xfeat[global_idx]
        mnn_count = float(registry.xfeat.match_count(query_features, gallery_feat))
        miewid_xfeat_row[int(local_idx)] = mnn_count
        lg_count = float("nan")
        if use_lighterglue:
            lg_count = float(registry.xfeat.match_count_lighterglue(query_features, gallery_feat))
            miewid_lg_row[int(local_idx)] = lg_count
        local_pairs.append(
            LocalScorePair(
                mnn=mnn_count,
                lg=lg_count,
                hit=str(identities[global_idx]) == true_identity,
            )
        )

    cal_hit, top_identity, top_global_idx, fused_score, top_miewid, top_xfeat, _ranked, _conf = (
        _cal_shortlist_rank(
            miewid_scores,
            miewid_xfeat_row,
            candidate_indices,
            identities,
            base.identity_to_uuid,
            true_identity,
            shortlist_n,
            miewid_calibrators,
        )
    )

    if top_global_idx >= 0:
        top_row = base.df.iloc[top_global_idx]
        top_path = Path(top_row["path"])
        top_bbox = row_bbox(top_row, use_bbox=use_bbox)
    else:
        top_path = query_path
        top_bbox = query_bbox

    true_row = _true_gallery_row(gallery_df, true_identity, query_side)
    pick = ComparisonPick(
        true_identity=true_identity,
        query_path=query_path,
        query_bbox=query_bbox,
        top_identity=top_identity,
        top_path=top_path,
        top_bbox=top_bbox,
        miewid_cal_hit=cal_hit,
        miewid_score=top_miewid,
        fused_score=fused_score,
        xfeat_count=top_xfeat,
        true_gallery_path=Path(true_row["path"]) if true_row is not None else None,
        true_gallery_bbox=row_bbox(true_row, use_bbox=use_bbox) if true_row is not None else None,
    )

    return QueryEvalResult(
        hits={
            "md": _top1_hit(md_scores, candidate_indices, identities, true_identity),
            "miewid": _top1_hit(miewid_scores, candidate_indices, identities, true_identity),
            "md_xfeat": _cascade_top1(
                md_scores, md_xfeat_row, candidate_indices, identities, true_identity, shortlist_n
            ),
            "miewid_xfeat": _cascade_top1(
                miewid_scores,
                miewid_xfeat_row,
                candidate_indices,
                identities,
                true_identity,
                shortlist_n,
            ),
            "miewid_cal": cal_hit,
            "miewid_lg": (
                _cascade_top1(
                    miewid_scores,
                    miewid_lg_row,
                    candidate_indices,
                    identities,
                    true_identity,
                    shortlist_n,
                )
                if use_lighterglue
                else False
            ),
        },
        pick=pick,
        local_pairs=tuple(local_pairs),
    )


def _run_cal_shortlist_compare(
    *,
    name: str,
    df: pd.DataFrame,
    test_idx: np.ndarray,
    gallery: MiewIdGallery,
    gallery_df: pd.DataFrame,
    miewid: MiewIdEmbedder,
    registry,
    shortlist_fraction: float,
    use_bbox: bool,
    score_mnn: bool = False,
) -> BenchmarkResult:
    states: list[QueryMatchState] = []
    local_pairs: list[LocalScorePair] = []
    t1 = time.time()
    for i, query_index in enumerate(test_idx):
        row = df.iloc[int(query_index)]
        state = evaluate_miewid_local_query(
            gallery=gallery,
            miewid=miewid,
            query_path=Path(row["path"]),
            query_side=str(row["orientation"]),
            true_identity=str(row["identity"]),
            query_bbox=row_bbox(row, use_bbox=use_bbox),
            registry=registry,
            shortlist_fraction=shortlist_fraction,
            score_mnn=score_mnn,
        )
        states.append(state)
        cal = state.cal_rows
        if score_mnn:
            local_pairs.extend(
                LocalScorePair(mnn=float(mnn), lg=float(lg), hit=bool(hit))
                for mnn, lg, hit in zip(cal.mnn_scores, cal.lg_scores, cal.mnn_hits, strict=True)
            )
        else:
            local_pairs.extend(
                LocalScorePair(mnn=float("nan"), lg=float(lg), hit=bool(hit))
                for lg, hit in zip(cal.lg_scores, cal.lg_hits, strict=True)
            )
        if (i + 1) % 20 == 0 or i + 1 == len(test_idx):
            print(f"  queries {i + 1}/{len(test_idx)}", flush=True)

    elapsed = time.time() - t1
    print(f"  scored in {elapsed:.1f}s ({elapsed / len(test_idx):.2f}s/query)")

    identities = gallery.base.df["identity"].to_numpy()
    miewid_top1 = np.zeros(len(states), dtype=bool)
    miewid_top5 = np.zeros(len(states), dtype=bool)
    lg_top1 = np.zeros(len(states), dtype=bool)
    lg_top5 = np.zeros(len(states), dtype=bool)
    dual_records: list[DualQueryRecord] = []
    cal_rows = [state.cal_rows for state in states]
    for i, state in enumerate(states):
        miewid_top1[i] = topk_hit(
            state.miewid_scores,
            state.candidate_indices,
            identities,
            state.true_identity,
            k=1,
        )
        miewid_top5[i] = topk_hit(
            state.miewid_scores,
            state.candidate_indices,
            identities,
            state.true_identity,
            k=5,
        )
        lg_s, lg_h, lg_x, lg_xh = concat_fit_arrays(cal_rows, skip=i, local="lg")
        lg_bundle = fit_calibrator_bundle(
            md_scores=lg_s, md_hits=lg_h, xfeat_scores=lg_x, xfeat_hits=lg_xh
        )
        _hit, top_id, _idx, _fused, _ms, _xf, ranked_ids, confidence = _cal_shortlist_rank(
            state.miewid_scores,
            state.lg_row,
            state.candidate_indices,
            identities,
            gallery.base.identity_to_uuid,
            state.true_identity,
            state.shortlist_n,
            lg_bundle,
        )
        lg_top1[i] = identity_in_topk(ranked_ids, state.true_identity, k=1)
        lg_top5[i] = identity_in_topk(ranked_ids, state.true_identity, k=5)
        query_row = df.iloc[int(test_idx[i])]
        dual_records.append(
            DualQueryRecord(
                true_identity=state.true_identity,
                side=str(query_row["orientation"]),
                top_identity=top_id,
                confidence=confidence,
                ranked_identities=tuple(ranked_ids),
            )
        )

    pos = [p.lg for p in local_pairs if p.hit]
    neg = [p.lg for p in local_pairs if not p.hit]
    print(
        f"  LighterGlue shortlist pairs n={len(local_pairs)} pos_rate="
        f"{(len(pos) / len(local_pairs)) if local_pairs else 0:.3f}"
    )
    if pos and neg:
        print(
            f"    LG pos_median={float(np.median(pos)):.1f} "
            f"neg_median={float(np.median(neg)):.1f}"
        )
    print(
        f"  top-1  MiewID={float(miewid_top1.mean()):.3f}  MiewID+LG={float(lg_top1.mean()):.3f}"
    )
    print(
        f"  top-5  MiewID={float(miewid_top5.mean()):.3f}  MiewID+LG={float(lg_top5.mean()):.3f}"
    )
    dual = score_dual_pairs(pair_left_right_queries(dual_records))
    print(
        f"  dual L+R pairs n={int(dual['n_pairs'])} "
        f"single_mean@1={dual['single_mean_top1']:.3f} "
        f"agree_rate={dual['agree_rate']:.3f} "
        f"agree_only@1={dual['agree_only_top1']:.3f} "
        f"fallback@1={dual['fallback_top1']:.3f} "
        f"unique_top5={dual['unique_top5_rate']:.3f} "
        f"unique_top5@1={dual['unique_top5_top1']:.3f} "
        f"rank1_or_top5@1={dual['list_pred_top1']:.3f}"
    )
    cases = dual_pair_cases(pair_left_right_queries(dual_records))
    disagrees = [row for row in cases if row["kind"] != "agree"]
    print(f"  dual agree n={len(cases) - len(disagrees)}  disagree n={len(disagrees)}")
    if disagrees:
        print("  DISAGREE cases (true | L#1 | R#1 | unique | fallback | kind)")
        for row in disagrees:
            unique = row["unique"] if row["unique"] is not None else "-"
            print(
                f"    {row['true']:<16} {row['left']:<16} {row['right']:<16} "
                f"{str(unique):<16} {row['fallback']:<16} {row['kind']}"
            )
            print(f"      L top5={list(row['left_top5'])}")
            print(f"      R top5={list(row['right_top5'])}")
    return BenchmarkResult(
        dataset=name,
        n_test=len(test_idx),
        hits={
            "miewid": float(miewid_top1.mean()),
            "miewid_top5": float(miewid_top5.mean()),
            "miewid_cal_lg": float(lg_top1.mean()),
            "miewid_cal_lg_top5": float(lg_top5.mean()),
            "dual_n_pairs": dual["n_pairs"],
            "dual_single_mean_top1": dual["single_mean_top1"],
            "dual_agree_rate": dual["agree_rate"],
            "dual_agree_only_top1": dual["agree_only_top1"],
            "dual_fallback_top1": dual["fallback_top1"],
            "dual_unique_top5_rate": dual["unique_top5_rate"],
            "dual_unique_top5_top1": dual["unique_top5_top1"],
            "dual_list_pred_top1": dual["list_pred_top1"],
        },
    )


def run_dataset_benchmark(
    *,
    name: str,
    df: pd.DataFrame,
    registry,
    miewid: MiewIdEmbedder,
    miewid_calibrators: CalibratorBundle | None,
    shortlist_fraction: float,
    seed: int,
    use_bbox: bool,
    log_samples: int = 0,
    log_dir: Path | None = None,
    use_lighterglue: bool = False,
    max_queries: int | None = None,
    max_identities: int | None = None,
    only_cal_shortlist: bool = False,
) -> BenchmarkResult:
    if max_identities is not None:
        keep = pd.unique(df["identity"].astype(str))[: max(0, max_identities)]
        df = df[df["identity"].astype(str).isin(set(keep))].reset_index(drop=True)
    val_idx, test_idx = split_calibration_one_per_side(df, seed=seed)
    if max_queries is not None:
        test_idx = test_idx[: max(0, max_queries)]
    gallery_df = df.iloc[val_idx].reset_index(drop=True)

    print(
        f"\n{name}: identities={df['identity'].nunique()} gallery={len(gallery_df)} "
        f"test={len(test_idx)} bbox_crop={use_bbox} shortlist={shortlist_fraction}"
    )

    t0 = time.time()
    base_gallery = build_benchmark_gallery(
        gallery_df,
        registry,
        get_settings(),
        use_bbox=use_bbox,
        skip_md=only_cal_shortlist,
    )
    gallery = build_miewid_gallery(base_gallery, miewid, use_bbox=use_bbox)
    print(f"  indexed {len(gallery.base.photos)} photos in {time.time() - t0:.1f}s")

    if only_cal_shortlist:
        return _run_cal_shortlist_compare(
            name=name,
            df=df,
            test_idx=test_idx,
            gallery=gallery,
            gallery_df=gallery_df,
            miewid=miewid,
            registry=registry,
            shortlist_fraction=shortlist_fraction,
            use_bbox=use_bbox,
            score_mnn=False,
        )

    hit_keys = ("md", "miewid", "md_xfeat", "miewid_xfeat", "miewid_cal")
    if use_lighterglue:
        hit_keys = hit_keys + ("miewid_lg",)
    hits = {key: np.zeros(len(test_idx), dtype=bool) for key in hit_keys}
    comparison_picks: list[ComparisonPick] = []
    local_pairs: list[LocalScorePair] = []

    t1 = time.time()
    for i, query_index in enumerate(test_idx):
        row = df.iloc[int(query_index)]
        result = evaluate_query(
            gallery=gallery,
            miewid=miewid,
            query_path=Path(row["path"]),
            query_side=str(row["orientation"]),
            true_identity=str(row["identity"]),
            query_bbox=row_bbox(row, use_bbox=use_bbox),
            registry=registry,
            shortlist_fraction=shortlist_fraction,
            miewid_calibrators=miewid_calibrators,
            gallery_df=gallery_df,
            use_bbox=use_bbox,
            use_lighterglue=use_lighterglue,
        )
        for key, value in result.hits.items():
            if key in hits:
                hits[key][i] = value
        comparison_picks.append(result.pick)
        local_pairs.extend(result.local_pairs)
        if (i + 1) % 20 == 0 or i + 1 == len(test_idx):
            print(f"  queries {i + 1}/{len(test_idx)}", flush=True)

    elapsed = time.time() - t1
    print(f"  done in {elapsed:.1f}s ({elapsed / len(test_idx):.2f}s/query)")

    if use_lighterglue:
        stats = summarize_local_scores(local_pairs)
        print(
            f"  MiewID-shortlist pairs n={int(stats['n'])} pos_rate={stats['pos_rate']:.3f} "
            f"corr(MNN,LG)={stats['corr']:.3f}"
        )
        print(
            f"    MNN pos_median={stats['mnn_pos_median']:.1f} "
            f"neg_median={stats['mnn_neg_median']:.1f}"
        )
        print(
            f"    LG  pos_median={stats['lg_pos_median']:.1f} "
            f"neg_median={stats['lg_neg_median']:.1f}"
        )

    if log_samples > 0 and log_dir is not None:
        saved = log_sample_comparisons(
            comparison_picks,
            log_dir,
            dataset=name,
            max_per_kind=log_samples,
        )
        if saved:
            print(f"  logged {len(saved)} comparison images -> {log_dir / name}")

    return BenchmarkResult(
        dataset=name,
        n_test=len(test_idx),
        hits={key: float(hits[key].mean()) for key in hit_keys},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/abui/@code/sides-matching/data"),
        help="Parent folder with ReunionTurtles/, AmvrakikosTurtles/, etc.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ReunionHawksbill", "Amvrakikos", "Zakynthos"],
        choices=sorted(DATASET_DIRS),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--bbox-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Crop to dataset head bbox before MD/MiewID/XFeat (Amvrakikos, Zakynthos)",
    )
    parser.add_argument(
        "--log-samples",
        type=int,
        default=0,
        help="Save this many hit/miss comparison images per dataset (0=off)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(".data/benchmark_comparisons"),
        help="Output directory for comparison JPEGs",
    )
    parser.add_argument(
        "--lighterglue",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also score MiewID shortlist with XFeat+LighterGlue (vs MNN)",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Evaluate only the first N test queries (smoke comparison)",
    )
    parser.add_argument(
        "--max-identities",
        type=int,
        default=None,
        help="Keep only the first N identities before the val/test split",
    )
    parser.add_argument(
        "--shortlist-fraction",
        type=float,
        default=None,
        help="MiewID shortlist as a fraction of same-side gallery (default: MATCH_SHORTLIST_FRACTION)",
    )
    parser.add_argument(
        "--only-cal-shortlist",
        action="store_true",
        help="Only run MiewID CalShortlist with XFeat LighterGlue",
    )
    args = parser.parse_args()

    settings = get_settings()
    shortlist_fraction = (
        args.shortlist_fraction
        if args.shortlist_fraction is not None
        else settings.match_shortlist_fraction
    )
    miewid_calibrators = None
    if not args.only_cal_shortlist:
        miewid_calibrators = CalibratorBundle.load(Path(settings.miewid_calibrator_dir))
        if miewid_calibrators is None:
            raise SystemExit(
                f"MiewID calibrators missing in {settings.miewid_calibrator_dir}; "
                "run scripts/export_miewid_calibration_pairs.py && scripts/fit_miewid_calibrators.py"
            )

    print(
        f"MiewID benchmark: same-side-held-out flip=False "
        f"shortlist_fraction={shortlist_fraction} seed={args.seed} "
        f"bbox_crop={args.bbox_crop} lighterglue={args.lighterglue or args.only_cal_shortlist} "
        f"lg_top_k={settings.xfeat_lighterglue_top_k} "
        f"only_cal_shortlist={args.only_cal_shortlist}"
    )

    print("Loading models (once)…")
    registry = load_models(settings, include_mega_descriptor=not args.only_cal_shortlist)
    miewid = registry.miewid

    results: list[BenchmarkResult] = []
    for name in args.datasets:
        df = load_benchmark_dataset(name, data_root=args.data_dir)
        results.append(
            run_dataset_benchmark(
                name=name,
                df=df,
                registry=registry,
                miewid=miewid,
                miewid_calibrators=miewid_calibrators,
                shortlist_fraction=shortlist_fraction,
                seed=args.seed,
                use_bbox=args.bbox_crop,
                log_samples=args.log_samples,
                log_dir=args.log_dir if args.log_samples > 0 else None,
                use_lighterglue=args.lighterglue or args.only_cal_shortlist,
                max_queries=args.max_queries,
                max_identities=args.max_identities,
                only_cal_shortlist=args.only_cal_shortlist,
            )
        )

    print("\n=== SUMMARY (individual top-1 / top-5) ===")
    if results and "miewid_cal_lg_top5" in results[0].hits:
        header = (
            f"{'dataset':<18} {'n':>4} "
            f"{'MiewID@1':>9} {'MiewID@5':>9} "
            f"{'Mi+LG@1':>8} {'Mi+LG@5':>8}"
        )
        print(header)
        print("-" * len(header))
        for row in results:
            h = row.hits
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['miewid']:9.3f} {h['miewid_top5']:9.3f} "
                f"{h['miewid_cal_lg']:8.3f} {h['miewid_cal_lg_top5']:8.3f}"
            )
        if any("dual_n_pairs" in row.hits for row in results):
            dual_header = (
                f"{'dataset':<18} {'pairs':>5} {'single@1':>9} "
                f"{'agree':>6} {'agree@1':>8} {'fallback@1':>11} "
                f"{'uTop5':>6} {'uTop5@1':>8} {'or@1':>6}"
            )
            print("\n=== DUAL L+R (same identity, two queries) ===")
            print(dual_header)
            print("-" * len(dual_header))
            for row in results:
                h = row.hits
                if "dual_n_pairs" not in h:
                    continue
                print(
                    f"{row.dataset:<18} {int(h['dual_n_pairs']):5d} "
                    f"{h['dual_single_mean_top1']:9.3f} "
                    f"{h['dual_agree_rate']:6.3f} "
                    f"{h['dual_agree_only_top1']:8.3f} "
                    f"{h['dual_fallback_top1']:11.3f} "
                    f"{h['dual_unique_top5_rate']:6.3f} "
                    f"{h['dual_unique_top5_top1']:8.3f} "
                    f"{h['dual_list_pred_top1']:6.3f}"
                )
        return
    if results and "miewid_cal_lg" in results[0].hits and "miewid_cal_mnn" not in results[0].hits:
        header = f"{'dataset':<18} {'n':>4} {'Mi+LG cal':>10}"
        print(header)
        print("-" * len(header))
        for row in results:
            print(f"{row.dataset:<18} {row.n_test:4d} {row.hits['miewid_cal_lg']:10.3f}")
        return
    if results and "miewid_cal_lg" in results[0].hits:
        header = f"{'dataset':<18} {'n':>4} {'Mi+MNN cal':>11} {'Mi+LG cal':>10}"
        print(header)
        print("-" * len(header))
        for row in results:
            h = row.hits
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['miewid_cal_mnn']:11.3f} {h['miewid_cal_lg']:10.3f}"
            )
        return
    if any("miewid_lg" in row.hits for row in results):
        header = (
            f"{'dataset':<18} {'n':>4} {'MD':>6} {'MiewID':>7} "
            f"{'MD+XF':>6} {'Mi+MNN':>7} {'Mi+LG':>6} {'MiCal':>6}"
        )
    else:
        header = (
            f"{'dataset':<18} {'n':>4} {'MD':>6} {'MiewID':>7} "
            f"{'MD+XF':>6} {'Mi+XF':>6} {'MiCal':>6}"
        )
    print(header)
    print("-" * len(header))
    for row in results:
        h = row.hits
        if "miewid_lg" in h:
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['md']:6.3f} {h['miewid']:7.3f} "
                f"{h['md_xfeat']:6.3f} {h['miewid_xfeat']:7.3f} "
                f"{h['miewid_lg']:6.3f} {h['miewid_cal']:6.3f}"
            )
        else:
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['md']:6.3f} {h['miewid']:7.3f} "
                f"{h['md_xfeat']:6.3f} {h['miewid_xfeat']:6.3f} {h['miewid_cal']:6.3f}"
            )


if __name__ == "__main__":
    main()
