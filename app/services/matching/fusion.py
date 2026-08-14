"""A CalShortlist fusion helpers (from compare_md_xfeat_cal_shortlist.py)."""

from __future__ import annotations

import numpy as np


def shortlist_order(md_row: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.flatnonzero(np.isfinite(md_row))
    order = finite[np.argsort(-md_row[finite])]
    return order[:top_n], order[top_n:]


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
