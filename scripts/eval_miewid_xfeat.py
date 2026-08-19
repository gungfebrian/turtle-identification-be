#!/usr/bin/env python3
"""MiewID + XFeat / CalShortlist eval on benchmark datasets.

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
from app.schemas.enums import MatchState
from app.services.matching.fusion import (
    SideRankedIdentity,
    calibrated_shortlist_fusion_row,
    classify_match_state,
    classify_paired_match_state,
    dual_query_prediction,
    merge_paired_identities,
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
    *,
    use_bbox: bool,
    extract_xfeat: bool = True,
) -> EvalGallery:
    from uuid import uuid5

    from app.repositories.gallery_repository import GalleryPhoto
    from scripts.eval_reunion_green import NS_REUNION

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
        feat = None
        if extract_xfeat:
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


def ranked_identities_from_scores(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    identities: np.ndarray,
) -> list[str]:
    """Best photo cosine per identity, highest first."""
    best: dict[str, float] = {}
    for score, idx in zip(scores.tolist(), candidate_indices.tolist(), strict=True):
        name = str(identities[int(idx)])
        value = float(score)
        if name not in best or value > best[name]:
            best[name] = value
    return sorted(best, key=best.get, reverse=True)


def shortlist_n_for_fraction(n_gallery: int, fraction: float) -> int:
    return min(int(n_gallery), max(1, round(float(fraction) * int(n_gallery))))


def score_miewid_shortlist_fractions(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    identities: np.ndarray,
    true_id: str,
    *,
    fractions: tuple[float, ...],
) -> dict[float, bool]:
    """True identity has a photo in the top round(frac × same-side photos)."""
    n = int(scores.size)
    return {
        float(frac): topk_hit(
            scores,
            candidate_indices,
            identities,
            true_id,
            k=shortlist_n_for_fraction(n, frac),
        )
        for frac in fractions
    }


@dataclass(frozen=True)
class DualQueryRecord:
    true_identity: str
    side: str
    top_identity: str
    confidence: float
    ranked_identities: tuple[str, ...] = ()
    ranked_sides: tuple[SideRankedIdentity, ...] = ()


def _normalize_side(side: str) -> str:
    text = str(side).strip().lower()
    if text in {"left", "l", "0"}:
        return "left"
    if text in {"right", "r", "1"}:
        return "right"
    return text


def count_held_out_lr_pairs(df: pd.DataFrame, *, seed: int) -> dict[str, int]:
    """Count identities that still have a held-out left and right query after the val split."""
    _val_idx, test_idx = split_calibration_one_per_side(df, seed=seed)
    test = df.iloc[test_idx]
    by_id: dict[str, set[str]] = {}
    for _, row in test.iterrows():
        side = _normalize_side(str(row["orientation"]))
        by_id.setdefault(str(row["identity"]), set()).add(side)
    n_pairs = sum(1 for sides in by_id.values() if "left" in sides and "right" in sides)
    return {
        "n_identities": int(df["identity"].nunique()),
        "n_test_photos": int(len(test_idx)),
        "n_held_out_lr_pairs": int(n_pairs),
    }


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


def _record_top_side(record: DualQueryRecord) -> tuple[float, float, bool]:
    if record.ranked_sides:
        top = record.ranked_sides[0]
        return float(top.fused_score), float(top.confidence), bool(top.above_threshold)
    return 0.0, float(record.confidence), False


def score_match_state_gates(
    records: list[DualQueryRecord],
    *,
    gallery_size: int,
    abs_threshold: float = 0.03,
    margin_threshold: float = 0.7,
    pair_disagree_min_fused_score: float = 0.05,
) -> dict[str, float]:
    """Closed-set match_state counts for single queries and L+R pairs."""
    empty = {
        "single_n": 0.0,
        "single_likely_n": 0.0,
        "single_review_n": 0.0,
        "single_none_n": 0.0,
        "single_likely_wrong_n": 0.0,
        "pair_n": 0.0,
        "pair_likely_n": 0.0,
        "pair_review_n": 0.0,
        "pair_none_n": 0.0,
        "pair_likely_wrong_n": 0.0,
        "pair_agree_n": 0.0,
        "pair_disagree_n": 0.0,
    }
    if not records:
        return empty

    single_likely = single_review = single_none = single_likely_wrong = 0
    for record in records:
        fused, confidence, _above = _record_top_side(record)
        state = classify_match_state(
            fused_score=fused,
            confidence=confidence,
            gallery_size=gallery_size,
            abs_threshold=abs_threshold,
            margin_threshold=margin_threshold,
        )
        hit = record.top_identity == record.true_identity
        if state is MatchState.LIKELY_MATCH:
            single_likely += 1
            if not hit:
                single_likely_wrong += 1
        elif state is MatchState.REVIEW:
            single_review += 1
        else:
            single_none += 1

    pairs = pair_left_right_queries(records)
    pair_likely = pair_review = pair_none = pair_likely_wrong = pair_agree = pair_disagree = 0
    for left, right in pairs:
        lf, lc, la = _record_top_side(left)
        rf, rc, ra = _record_top_side(right)
        picked, agreed, conf = dual_query_prediction(
            left.top_identity or None,
            lc,
            right.top_identity or None,
            rc,
        )
        if agreed:
            pair_agree += 1
        else:
            pair_disagree += 1
        if picked is None:
            state = MatchState.NO_RELIABLE_MATCH
        else:
            state = classify_paired_match_state(
                agreed=agreed,
                confidence=conf,
                gallery_size=gallery_size,
                abs_threshold=abs_threshold,
                margin_threshold=margin_threshold,
                pair_disagree_min_fused_score=pair_disagree_min_fused_score,
                fused_a=lf,
                fused_b=rf,
                abs_ok_a=la,
                abs_ok_b=ra,
                confidence_a=lc,
                confidence_b=rc,
                has_a=bool(left.top_identity),
                has_b=bool(right.top_identity),
            )
        hit = picked == left.true_identity
        if state is MatchState.LIKELY_MATCH:
            pair_likely += 1
            if not hit:
                pair_likely_wrong += 1
        elif state is MatchState.REVIEW:
            pair_review += 1
        else:
            pair_none += 1

    return {
        "single_n": float(len(records)),
        "single_likely_n": float(single_likely),
        "single_review_n": float(single_review),
        "single_none_n": float(single_none),
        "single_likely_wrong_n": float(single_likely_wrong),
        "pair_n": float(len(pairs)),
        "pair_likely_n": float(pair_likely),
        "pair_review_n": float(pair_review),
        "pair_none_n": float(pair_none),
        "pair_likely_wrong_n": float(pair_likely_wrong),
        "pair_agree_n": float(pair_agree),
        "pair_disagree_n": float(pair_disagree),
    }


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


def _sides_for_record(record: DualQueryRecord) -> list[SideRankedIdentity]:
    if record.ranked_sides:
        return list(record.ranked_sides)
    ranked = record.ranked_identities or ((record.top_identity,) if record.top_identity else ())
    return [
        SideRankedIdentity(
            identity=identity,
            rank=rank,
            fused_score=1.0 / rank,
            global_score=1.0 / rank,
            confidence=record.confidence if rank == 1 else 0.0,
            above_threshold=rank == 1,
        )
        for rank, identity in enumerate(ranked, start=1)
    ]


def score_merge_variants(
    pairs: list[tuple[DualQueryRecord, DualQueryRecord]],
    *,
    rrf_k_values: tuple[int, ...] = (5, 10, 20, 60),
) -> dict[str, float]:
    n = len(pairs)
    out: dict[str, float] = {"merge_n_pairs": float(n)}
    if n == 0:
        for rrf_k in rrf_k_values:
            for weight_name in ("conf", "equal"):
                prefix = f"merge_{weight_name}_k{rrf_k}"
                out[f"{prefix}_top1"] = 0.0
                out[f"{prefix}_top3"] = 0.0
                out[f"{prefix}_top5"] = 0.0
        out["merge_agree_top1"] = 0.0
        out["merge_disagree_top1"] = 0.0
        return out

    agree_hits = 0
    disagree_hits = 0
    agree_n = 0
    disagree_n = 0
    hits: dict[str, list[bool]] = {}
    for rrf_k in rrf_k_values:
        for weight_name in ("conf", "equal"):
            prefix = f"merge_{weight_name}_k{rrf_k}"
            hits[f"{prefix}_top1"] = []
            hits[f"{prefix}_top3"] = []
            hits[f"{prefix}_top5"] = []

    for left, right in pairs:
        true_id = left.true_identity
        left_sides = _sides_for_record(left)
        right_sides = _sides_for_record(right)
        _, agreed, _ = dual_query_prediction(
            left.top_identity,
            left.confidence,
            right.top_identity,
            right.confidence,
        )
        primary = merge_paired_identities(left_sides, right_sides, rrf_k=10, equal_weights=False)
        ranked_ids = [item.identity for item in primary]
        if agreed:
            agree_n += 1
            agree_hits += int(bool(ranked_ids) and ranked_ids[0] == true_id)
        else:
            disagree_n += 1
            disagree_hits += int(bool(ranked_ids) and ranked_ids[0] == true_id)
        for rrf_k in rrf_k_values:
            for equal_weights, weight_name in ((False, "conf"), (True, "equal")):
                merged = merge_paired_identities(
                    left_sides,
                    right_sides,
                    rrf_k=rrf_k,
                    equal_weights=equal_weights,
                )
                names = [item.identity for item in merged]
                prefix = f"merge_{weight_name}_k{rrf_k}"
                hits[f"{prefix}_top1"].append(true_id in names[:1])
                hits[f"{prefix}_top3"].append(true_id in names[:3])
                hits[f"{prefix}_top5"].append(true_id in names[:5])

    for key, values in hits.items():
        out[key] = float(np.mean(values)) if values else 0.0
    out["merge_agree_top1"] = (agree_hits / agree_n) if agree_n else 0.0
    out["merge_disagree_top1"] = (disagree_hits / disagree_n) if disagree_n else 0.0
    return out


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
) -> tuple[bool, str, int, float, float, float, list[str], float, list[SideRankedIdentity]]:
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
        return False, "", -1, 0.0, 0.0, 0.0, [], 0.0, []

    top_uuid, (fused, miewid_score, global_idx, xfeat_count) = ranked[0]
    top_identity = uuid_to_identity[top_uuid]
    hit = top_uuid == identity_to_uuid[true_identity]
    shares = rival_margin_share(np.array([item[1][0] for item in ranked], dtype=np.float64))
    confidence = float(shares[0]) if shares.size else 0.0
    ranked_sides = [
        SideRankedIdentity(
            identity=uuid_to_identity[uid],
            rank=rank,
            fused_score=float(item[0]),
            global_score=float(item[1]),
            confidence=float(share),
            above_threshold=float(item[0]) >= 0.03,
        )
        for rank, ((uid, item), share) in enumerate(zip(ranked, shares, strict=True), start=1)
    ]
    return (
        hit,
        top_identity,
        global_idx,
        fused,
        miewid_score,
        xfeat_count,
        ranked_identities,
        confidence,
        ranked_sides,
    )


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
    """MiewID shortlist + XFeat MNN and/or LighterGlue counts."""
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

    query_miewid = miewid.encode_path(query_path, flip=False, bbox=query_bbox).detach().cpu().numpy()
    query_features = registry.xfeat.extract_features(query_path, flip=False, bbox=query_bbox)

    candidate_indices = _same_side_indices(base.df, query_side)
    miewid_scores = gallery.miewid_embeddings[candidate_indices] @ query_miewid.astype(
        np.float64
    )

    n_gallery = len(candidate_indices)
    shortlist_n = max(1, round(shortlist_fraction * n_gallery))
    shortlist_n = min(shortlist_n, n_gallery)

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

    cal_hit, top_identity, top_global_idx, fused_score, top_miewid, top_xfeat, _ranked, _conf, _sides = (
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
            "miewid": _top1_hit(miewid_scores, candidate_indices, identities, true_identity),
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
    miewid_top3 = np.zeros(len(states), dtype=bool)
    miewid_top5 = np.zeros(len(states), dtype=bool)
    lg_top1 = np.zeros(len(states), dtype=bool)
    lg_top3 = np.zeros(len(states), dtype=bool)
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
        miewid_top3[i] = topk_hit(
            state.miewid_scores,
            state.candidate_indices,
            identities,
            state.true_identity,
            k=3,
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
        _hit, top_id, _idx, _fused, _ms, _xf, ranked_ids, confidence, ranked_sides = _cal_shortlist_rank(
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
        lg_top3[i] = identity_in_topk(ranked_ids, state.true_identity, k=3)
        lg_top5[i] = identity_in_topk(ranked_ids, state.true_identity, k=5)
        query_row = df.iloc[int(test_idx[i])]
        dual_records.append(
            DualQueryRecord(
                true_identity=state.true_identity,
                side=str(query_row["orientation"]),
                top_identity=top_id,
                confidence=confidence,
                ranked_identities=tuple(ranked_ids),
                ranked_sides=tuple(ranked_sides),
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
        f"  top-3  MiewID={float(miewid_top3.mean()):.3f}  MiewID+LG={float(lg_top3.mean()):.3f}"
    )
    print(
        f"  top-5  MiewID={float(miewid_top5.mean()):.3f}  MiewID+LG={float(lg_top5.mean()):.3f}"
    )
    dual = score_dual_pairs(pair_left_right_queries(dual_records))
    merge = score_merge_variants(pair_left_right_queries(dual_records))
    gates = score_match_state_gates(
        dual_records,
        gallery_size=int(gallery.base.df["identity"].nunique()),
    )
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
    print(
        f"  merge guarded RRF conf k10 "
        f"top1={merge['merge_conf_k10_top1']:.3f} "
        f"top3={merge['merge_conf_k10_top3']:.3f} "
        f"top5={merge['merge_conf_k10_top5']:.3f} "
        f"agree@1={merge['merge_agree_top1']:.3f} "
        f"disagree@1={merge['merge_disagree_top1']:.3f}"
    )
    print(
        f"  match_state single n={int(gates['single_n'])} "
        f"likely={int(gates['single_likely_n'])} "
        f"review={int(gates['single_review_n'])} "
        f"none={int(gates['single_none_n'])} "
        f"likely_wrong={int(gates['single_likely_wrong_n'])}"
    )
    print(
        f"  match_state pair n={int(gates['pair_n'])} "
        f"likely={int(gates['pair_likely_n'])} "
        f"review={int(gates['pair_review_n'])} "
        f"none={int(gates['pair_none_n'])} "
        f"likely_wrong={int(gates['pair_likely_wrong_n'])} "
        f"agree={int(gates['pair_agree_n'])} "
        f"disagree={int(gates['pair_disagree_n'])}"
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
            "miewid_top3": float(miewid_top3.mean()),
            "miewid_top5": float(miewid_top5.mean()),
            "miewid_cal_lg": float(lg_top1.mean()),
            "miewid_cal_lg_top3": float(lg_top3.mean()),
            "miewid_cal_lg_top5": float(lg_top5.mean()),
            "dual_n_pairs": dual["n_pairs"],
            "dual_single_mean_top1": dual["single_mean_top1"],
            "dual_agree_rate": dual["agree_rate"],
            "dual_agree_only_top1": dual["agree_only_top1"],
            "dual_fallback_top1": dual["fallback_top1"],
            "dual_unique_top5_rate": dual["unique_top5_rate"],
            "dual_unique_top5_top1": dual["unique_top5_top1"],
            "dual_list_pred_top1": dual["list_pred_top1"],
            **{f"gate_{key}": value for key, value in gates.items()},
            **merge,
        },
    )


MIEWID_ONLY_FRACTIONS = (0.4, 0.5, 0.7)


def _run_miewid_only(
    *,
    name: str,
    df: pd.DataFrame,
    test_idx: np.ndarray,
    gallery: MiewIdGallery,
    miewid: MiewIdEmbedder,
    use_bbox: bool,
    fractions: tuple[float, ...],
) -> BenchmarkResult:
    identities = gallery.base.df["identity"].to_numpy()
    id_top1 = np.zeros(len(test_idx), dtype=bool)
    id_top3 = np.zeros(len(test_idx), dtype=bool)
    id_top5 = np.zeros(len(test_idx), dtype=bool)
    coverage = {frac: np.zeros(len(test_idx), dtype=bool) for frac in fractions}
    n_side: list[int] = []
    dual_records: list[DualQueryRecord] = []
    t1 = time.time()
    for i, query_index in enumerate(test_idx):
        row = df.iloc[int(query_index)]
        query_side = str(row["orientation"])
        true_id = str(row["identity"])
        query_bbox = row_bbox(row, use_bbox=use_bbox)
        query_miewid = miewid.encode_path(
            Path(row["path"]),
            flip=False,
            bbox=query_bbox,
        ).detach().cpu().numpy()
        candidate_indices = _same_side_indices(gallery.base.df, query_side)
        scores = gallery.miewid_embeddings[candidate_indices] @ query_miewid.astype(np.float64)
        n_side.append(int(scores.size))
        ranked = ranked_identities_from_scores(scores, candidate_indices, identities)
        id_top1[i] = identity_in_topk(ranked, true_id, k=1)
        id_top3[i] = identity_in_topk(ranked, true_id, k=3)
        id_top5[i] = identity_in_topk(ranked, true_id, k=5)
        hits = score_miewid_shortlist_fractions(
            scores,
            candidate_indices,
            identities,
            true_id,
            fractions=fractions,
        )
        for frac, hit in hits.items():
            coverage[frac][i] = hit
        best_by_id: dict[str, float] = {}
        for score, idx in zip(scores.tolist(), candidate_indices.tolist(), strict=True):
            ident = str(identities[int(idx)])
            value = float(score)
            if ident not in best_by_id or value > best_by_id[ident]:
                best_by_id[ident] = value
        fused = np.array([best_by_id[name] for name in ranked], dtype=np.float64)
        conf = float(rival_margin_share(fused)[0]) if ranked else 0.0
        dual_records.append(
            DualQueryRecord(
                true_identity=true_id,
                side=query_side,
                top_identity=ranked[0] if ranked else "",
                confidence=conf,
                ranked_identities=tuple(ranked),
            )
        )
        if (i + 1) % 20 == 0 or i + 1 == len(test_idx):
            print(f"  queries {i + 1}/{len(test_idx)}", flush=True)

    elapsed = time.time() - t1
    print(f"  scored in {elapsed:.1f}s ({elapsed / max(len(test_idx), 1):.2f}s/query)")
    mean_side = float(np.mean(n_side)) if n_side else 0.0
    print(
        f"  identity  @1={float(id_top1.mean()):.3f}  "
        f"@3={float(id_top3.mean()):.3f}  @5={float(id_top5.mean()):.3f}  "
        f"mean_same_side={mean_side:.1f}"
    )
    cov_bits = "  ".join(
        f"@{int(frac * 100)}%={float(coverage[frac].mean()):.3f}"
        f"(N≈{shortlist_n_for_fraction(round(mean_side), frac)})"
        for frac in fractions
    )
    print(f"  photo shortlist coverage  {cov_bits}")
    dual = score_dual_pairs(pair_left_right_queries(dual_records))
    print(
        f"  dual L+R pairs n={int(dual['n_pairs'])} "
        f"fallback@1={dual['fallback_top1']:.3f} "
        f"agree_rate={dual['agree_rate']:.3f}"
    )
    hits: dict[str, float] = {
        "miewid": float(id_top1.mean()),
        "miewid_top3": float(id_top3.mean()),
        "miewid_top5": float(id_top5.mean()),
        "miewid_mean_same_side": mean_side,
        "dual_n_pairs": dual["n_pairs"],
        "dual_fallback_top1": dual["fallback_top1"],
        "dual_agree_rate": dual["agree_rate"],
    }
    for frac in fractions:
        hits[f"miewid_shortlist_{int(frac * 100)}"] = float(coverage[frac].mean())
        hits[f"miewid_shortlist_n_{int(frac * 100)}"] = float(
            shortlist_n_for_fraction(round(mean_side), frac)
        )
    return BenchmarkResult(dataset=name, n_test=len(test_idx), hits=hits)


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
    miewid_only: bool = False,
    shortlist_fractions: tuple[float, ...] = MIEWID_ONLY_FRACTIONS,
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
        f"{' miewid_only' if miewid_only else ''}"
    )

    t0 = time.time()
    base_gallery = build_benchmark_gallery(
        gallery_df,
        registry,
        use_bbox=use_bbox,
        extract_xfeat=not miewid_only,
    )
    gallery = build_miewid_gallery(base_gallery, miewid, use_bbox=use_bbox)
    print(f"  indexed {len(gallery.base.photos)} photos in {time.time() - t0:.1f}s")

    if miewid_only:
        return _run_miewid_only(
            name=name,
            df=df,
            test_idx=test_idx,
            gallery=gallery,
            miewid=miewid,
            use_bbox=use_bbox,
            fractions=shortlist_fractions,
        )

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

    hit_keys = ("miewid", "miewid_xfeat", "miewid_cal")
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
    parser.add_argument(
        "--miewid-only",
        action="store_true",
        help="Skip XFeat/LighterGlue; report identity @1/@3/@5 and photo-shortlist coverage",
    )
    parser.add_argument(
        "--shortlist-fractions",
        type=float,
        nargs="+",
        default=None,
        help="Photo-shortlist fractions for --miewid-only (default: 0.4 0.5 0.7)",
    )
    args = parser.parse_args()

    settings = get_settings()
    shortlist_fraction = (
        args.shortlist_fraction
        if args.shortlist_fraction is not None
        else settings.match_shortlist_fraction
    )
    shortlist_fractions = tuple(
        args.shortlist_fractions
        if args.shortlist_fractions is not None
        else MIEWID_ONLY_FRACTIONS
    )
    miewid_calibrators = None
    if not args.only_cal_shortlist and not args.miewid_only:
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
        f"only_cal_shortlist={args.only_cal_shortlist} miewid_only={args.miewid_only} "
        f"shortlist_fractions={shortlist_fractions}"
    )

    print("Loading models (once)…")
    registry = load_models(settings)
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
                miewid_only=args.miewid_only,
                shortlist_fractions=shortlist_fractions,
            )
        )

    print("\n=== SUMMARY (individual top-1 / top-3 / top-5) ===")
    if results and any(key.startswith("miewid_shortlist_") for key in results[0].hits):
        fracs = []
        for key in results[0].hits:
            if key.startswith("miewid_shortlist_") and not key.startswith("miewid_shortlist_n_"):
                fracs.append(int(key.rsplit("_", 1)[-1]))
        fracs = sorted(fracs)
        header = (
            f"{'dataset':<18} {'n':>4} {'sideN':>6} "
            f"{'MiewID@1':>9} {'MiewID@3':>9} {'MiewID@5':>9} "
            + " ".join(f"{'@'+str(p)+'%':>7}" for p in fracs)
        )
        print(header)
        print("-" * len(header))
        for row in results:
            h = row.hits
            cov = " ".join(f"{h[f'miewid_shortlist_{p}']:7.3f}" for p in fracs)
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h.get('miewid_mean_same_side', 0.0):6.1f} "
                f"{h['miewid']:9.3f} {h.get('miewid_top3', 0.0):9.3f} "
                f"{h.get('miewid_top5', 0.0):9.3f} {cov}"
            )
        return
    if results and "miewid_cal_lg_top5" in results[0].hits:
        header = (
            f"{'dataset':<18} {'n':>4} "
            f"{'MiewID@1':>9} {'MiewID@3':>9} {'MiewID@5':>9} "
            f"{'Mi+LG@1':>8} {'Mi+LG@3':>8} {'Mi+LG@5':>8}"
        )
        print(header)
        print("-" * len(header))
        for row in results:
            h = row.hits
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['miewid']:9.3f} {h.get('miewid_top3', 0.0):9.3f} {h['miewid_top5']:9.3f} "
                f"{h['miewid_cal_lg']:8.3f} {h.get('miewid_cal_lg_top3', 0.0):8.3f} "
                f"{h['miewid_cal_lg_top5']:8.3f}"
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
            merge_header = (
                f"{'dataset':<18} {'pairs':>5} {'fb@1':>6} "
                f"{'c10@1':>6} {'c10@3':>6} {'c10@5':>6} "
                f"{'e10@1':>6} {'agree@1':>8} {'dis@1':>6}"
            )
            print("\n=== MERGED LIST (guarded RRF) ===")
            print(merge_header)
            print("-" * len(merge_header))
            for row in results:
                h = row.hits
                if "merge_conf_k10_top1" not in h:
                    continue
                print(
                    f"{row.dataset:<18} {int(h['dual_n_pairs']):5d} "
                    f"{h['dual_fallback_top1']:6.3f} "
                    f"{h['merge_conf_k10_top1']:6.3f} "
                    f"{h['merge_conf_k10_top3']:6.3f} "
                    f"{h['merge_conf_k10_top5']:6.3f} "
                    f"{h['merge_equal_k10_top1']:6.3f} "
                    f"{h['merge_agree_top1']:8.3f} "
                    f"{h['merge_disagree_top1']:6.3f}"
                )
            if any("gate_single_n" in row.hits for row in results):
                gate_header = (
                    f"{'dataset':<18} {'n':>4} {'sLikely':>8} {'sReview':>8} "
                    f"{'sNone':>6} {'sFA':>5} {'pLikely':>8} {'pReview':>8} "
                    f"{'pNone':>6} {'pFA':>5}"
                )
                print("\n=== MATCH_STATE GATES (closed-set) ===")
                print(gate_header)
                print("-" * len(gate_header))
                for row in results:
                    h = row.hits
                    if "gate_single_n" not in h:
                        continue
                    print(
                        f"{row.dataset:<18} {int(h['gate_single_n']):4d} "
                        f"{int(h['gate_single_likely_n']):8d} "
                        f"{int(h['gate_single_review_n']):8d} "
                        f"{int(h['gate_single_none_n']):6d} "
                        f"{int(h['gate_single_likely_wrong_n']):5d} "
                        f"{int(h['gate_pair_likely_n']):8d} "
                        f"{int(h['gate_pair_review_n']):8d} "
                        f"{int(h['gate_pair_none_n']):6d} "
                        f"{int(h['gate_pair_likely_wrong_n']):5d}"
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
            f"{'dataset':<18} {'n':>4} {'MiewID':>7} "
            f"{'Mi+MNN':>7} {'Mi+LG':>6} {'MiCal':>6}"
        )
    else:
        header = (
            f"{'dataset':<18} {'n':>4} {'MiewID':>7} "
            f"{'Mi+XF':>6} {'MiCal':>6}"
        )
    print(header)
    print("-" * len(header))
    for row in results:
        h = row.hits
        if "miewid_lg" in h:
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['miewid']:7.3f} "
                f"{h['miewid_xfeat']:7.3f} "
                f"{h['miewid_lg']:6.3f} {h['miewid_cal']:6.3f}"
            )
        else:
            print(
                f"{row.dataset:<18} {row.n_test:4d} "
                f"{h['miewid']:7.3f} "
                f"{h['miewid_xfeat']:6.3f} {h['miewid_cal']:6.3f}"
            )


if __name__ == "__main__":
    main()
