"""A CalShortlist fusion helpers (from compare_md_xfeat_cal_shortlist.py)."""

from __future__ import annotations

from typing import TypeVar

import numpy as np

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
