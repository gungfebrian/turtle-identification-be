"""A CalShortlist fusion helpers (from compare_md_xfeat_cal_shortlist.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from app.schemas.enums import MatchState

T = TypeVar("T")


def shortlist_order(md_row: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.flatnonzero(np.isfinite(md_row))
    order = finite[np.argsort(-md_row[finite])]
    return order[:top_n], order[top_n:]


def rival_margin_share(fused_scores: np.ndarray) -> np.ndarray:
    """UI confidence: each identity vs its strongest rival.

    Rank-1 uses rank-2 as the rival; everyone else uses rank-1. A long
    shortlist tail no longer dilutes a clear winner. Not P(correct ID).
    """
    x = np.asarray(fused_scores, dtype=np.float64)
    mass = np.where(np.isfinite(x) & (x > 0.0), x, 0.0)
    n = int(mass.size)
    if n == 0:
        return mass
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    overall_max = float(mass.max())
    second_max = float(np.partition(mass, -2)[-2])
    unique_leader = int(np.count_nonzero(mass == overall_max)) == 1
    rival = np.where((mass == overall_max) & unique_leader, second_max, overall_max)
    denom = mass + rival
    out = np.full(n, 0.5, dtype=np.float64)
    np.divide(mass, denom, out=out, where=denom > 0.0)
    return out


def confidence_percent(confidence: float) -> int:
    """Display percent derived from rival-margin confidence, not fused_score."""
    return int(round(min(max(float(confidence), 0.0), 1.0) * 100.0))


def classify_match_state(
    *,
    fused_score: float,
    confidence: float,
    gallery_size: int,
    abs_threshold: float,
    margin_threshold: float,
) -> MatchState:
    abs_ok = float(fused_score) >= abs_threshold
    margin_ok = gallery_size >= 2 and float(confidence) >= margin_threshold
    if abs_ok and margin_ok:
        return MatchState.LIKELY_MATCH
    if abs_ok or margin_ok:
        return MatchState.REVIEW
    return MatchState.NO_RELIABLE_MATCH


def public_candidates(
    candidates: list[T],
    match_state: MatchState,
    *,
    empty_on_no_reliable: bool,
) -> list[T]:
    if empty_on_no_reliable and match_state is MatchState.NO_RELIABLE_MATCH:
        return []
    return candidates


def classify_paired_match_state(
    *,
    agreed: bool,
    confidence: float,
    gallery_size: int,
    abs_threshold: float,
    margin_threshold: float,
    pair_disagree_min_fused_score: float,
    fused_a: float,
    fused_b: float,
    abs_ok_a: bool,
    abs_ok_b: bool,
    confidence_a: float,
    confidence_b: float,
    has_a: bool = True,
    has_b: bool = True,
) -> MatchState:
    """Pair-level evidence gate used by `/match/pair` and eval."""
    if agreed:
        fused = 0.0
        if abs_ok_a and abs_ok_b:
            fused = min(float(fused_a), float(fused_b))
        return classify_match_state(
            fused_score=fused,
            confidence=confidence,
            gallery_size=gallery_size,
            abs_threshold=abs_threshold,
            margin_threshold=margin_threshold,
        )
    if not has_a and has_b:
        winner_fused, winner_confidence = float(fused_b), float(confidence_b)
    elif not has_b:
        winner_fused, winner_confidence = float(fused_a), float(confidence_a)
    elif float(confidence_b) > float(confidence_a):
        winner_fused, winner_confidence = float(fused_b), float(confidence_b)
    else:
        winner_fused, winner_confidence = float(fused_a), float(confidence_a)
    return classify_match_state(
        fused_score=winner_fused,
        confidence=winner_confidence,
        gallery_size=gallery_size,
        abs_threshold=pair_disagree_min_fused_score,
        margin_threshold=margin_threshold,
    )


def dual_query_consensus(
    id_a: T | None,
    confidence_a: float,
    id_b: T | None,
    confidence_b: float,
) -> tuple[bool, T | None, float]:
    """Two independent queries: same rank-1 turtle → combined confidence.

    Combined is ``1 - (1 - c_a)(1 - c_b)`` (independent evidence). Disagree
    or a missing rank-1 → not agreed, confidence 0.
    """
    if id_a is None or id_b is None or id_a != id_b:
        return False, None, 0.0
    ca = min(max(float(confidence_a), 0.0), 1.0)
    cb = min(max(float(confidence_b), 0.0), 1.0)
    return True, id_a, 1.0 - (1.0 - ca) * (1.0 - cb)


def dual_query_prediction(
    id_a: T | None,
    confidence_a: float,
    id_b: T | None,
    confidence_b: float,
) -> tuple[T | None, bool, float]:
    """Agree when rank-1 IDs match; otherwise take the higher-confidence rank-1."""
    agreed, uid, conf = dual_query_consensus(id_a, confidence_a, id_b, confidence_b)
    if agreed:
        return uid, True, conf
    ca = min(max(float(confidence_a), 0.0), 1.0)
    cb = min(max(float(confidence_b), 0.0), 1.0)
    if id_a is None and id_b is None:
        return None, False, 0.0
    if id_a is None:
        return id_b, False, cb
    if id_b is None or cb > ca:
        return id_b, False, cb
    return id_a, False, ca


def unique_topk_overlap(ranked_a: list[T], ranked_b: list[T], *, k: int = 5) -> T | None:
    """If exactly one identity appears in both top-k lists, return it.

    Left rank-1 Alex and right rank-1 Michael still match on Alex when Alex
    is the only shared name in the two top-k lists.
    """
    overlap = set(ranked_a[:k]) & set(ranked_b[:k])
    if len(overlap) != 1:
        return None
    return next(iter(overlap))


def dual_list_prediction(ranked_a: list[T], ranked_b: list[T], *, k: int = 5) -> T | None:
    """Prefer the unique top-k overlap; otherwise keep a shared rank-1."""
    overlap = unique_topk_overlap(ranked_a, ranked_b, k=k)
    if overlap is not None:
        return overlap
    if ranked_a and ranked_b and ranked_a[0] == ranked_b[0]:
        return ranked_a[0]
    return None


def rank_from_shortlist(
    md_sim: np.ndarray,
    short_scores: np.ndarray,
    short: np.ndarray,
    rest: np.ndarray,
    query_index: int,
) -> np.ndarray:
    scores = np.where(np.isfinite(short_scores), short_scores, -np.inf)
    rerank = short[np.lexsort((-md_sim[query_index, short], -scores))]
    ranked = np.concatenate([rerank, rest])
    out = np.full(md_sim.shape[1], -np.inf, dtype=np.float64)
    out[ranked] = np.arange(len(ranked), 0, -1, dtype=np.float64)
    return out


def calibrated_shortlist_fusion_row(
    md_row: np.ndarray,
    cal_md_row: np.ndarray,
    cal_xfeat_row: np.ndarray,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return fused rank scores and components for one query row."""
    short, rest = shortlist_order(md_row, top_n)
    fused_short = 0.5 * (cal_md_row[short] + cal_xfeat_row[short])
    rank_scores = rank_from_shortlist(
        md_row.reshape(1, -1),
        fused_short,
        short,
        rest,
        0,
    )
    return rank_scores, short, fused_short, rest


@dataclass(frozen=True)
class SideRankedIdentity:
    identity: str
    rank: int
    fused_score: float
    global_score: float
    confidence: float
    above_threshold: bool


@dataclass(frozen=True)
class MergedIdentity:
    identity: str
    rank: int
    merge_rank_score: float
    fused_score: float
    global_score: float
    confidence: float
    confidence_percent: int
    agreed: bool
    left_rank: int | None
    right_rank: int | None
    left_fused: float | None
    right_fused: float | None


def _side_weight(top: SideRankedIdentity | None) -> float:
    if top is None:
        return 0.0
    if not top.above_threshold:
        return 0.0
    return min(max(float(top.confidence), 0.0), 1.0)


def _normalize_weights(left_w: float, right_w: float) -> tuple[float, float]:
    total = left_w + right_w
    if total <= 0.0:
        return 0.5, 0.5
    return left_w / total, right_w / total


def merge_paired_identities(
    left: list[SideRankedIdentity],
    right: list[SideRankedIdentity],
    *,
    rrf_k: int = 10,
    equal_weights: bool = False,
) -> list[MergedIdentity]:
    """Guarded fallback top-1, then confidence-weighted RRF for the rest."""
    left_by_id = {item.identity: item for item in left}
    right_by_id = {item.identity: item for item in right}
    identities = list(
        dict.fromkeys([*(item.identity for item in left), *(item.identity for item in right)])
    )

    left_top = left[0] if left else None
    right_top = right[0] if right else None
    winner, agreed, _conf = dual_query_prediction(
        None if left_top is None else left_top.identity,
        0.0 if left_top is None else left_top.confidence,
        None if right_top is None else right_top.identity,
        0.0 if right_top is None else right_top.confidence,
    )

    if equal_weights:
        w_left, w_right = 0.5, 0.5
    else:
        w_left, w_right = _normalize_weights(_side_weight(left_top), _side_weight(right_top))

    def rrf_score(identity: str) -> float:
        score = 0.0
        left_item = left_by_id.get(identity)
        right_item = right_by_id.get(identity)
        if left_item is not None:
            score += w_left / (rrf_k + left_item.rank)
        if right_item is not None:
            score += w_right / (rrf_k + right_item.rank)
        return score

    def best_fused(identity: str) -> float:
        values: list[float] = []
        if identity in left_by_id:
            values.append(left_by_id[identity].fused_score)
        if identity in right_by_id:
            values.append(right_by_id[identity].fused_score)
        return max(values) if values else 0.0

    def best_global(identity: str) -> float:
        values: list[float] = []
        if identity in left_by_id:
            values.append(left_by_id[identity].global_score)
        if identity in right_by_id:
            values.append(right_by_id[identity].global_score)
        return max(values) if values else 0.0

    remainder = [identity for identity in identities if identity != winner]
    remainder.sort(
        key=lambda identity: (
            -rrf_score(identity),
            -best_fused(identity),
            -best_global(identity),
            str(identity),
        )
    )
    ordered = ([winner] if winner is not None else []) + remainder

    rank_keys = np.array(
        [1.0 if identity == winner else rrf_score(identity) for identity in ordered],
        dtype=np.float64,
    )
    shares = rival_margin_share(rank_keys)

    merged: list[MergedIdentity] = []
    for rank, (identity, share) in enumerate(zip(ordered, shares, strict=True), start=1):
        left_item = left_by_id.get(identity)
        right_item = right_by_id.get(identity)
        merged.append(
            MergedIdentity(
                identity=identity,
                rank=rank,
                merge_rank_score=1.0 if identity == winner else rrf_score(identity),
                fused_score=best_fused(identity),
                global_score=best_global(identity),
                confidence=float(share),
                confidence_percent=confidence_percent(float(share)),
                agreed=bool(agreed and identity == winner),
                left_rank=None if left_item is None else left_item.rank,
                right_rank=None if right_item is None else right_item.rank,
                left_fused=None if left_item is None else left_item.fused_score,
                right_fused=None if right_item is None else right_item.fused_score,
            )
        )
    return merged
