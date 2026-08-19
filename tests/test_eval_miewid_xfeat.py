from app.schemas.enums import MatchState
from app.services.matching.fusion import SideRankedIdentity
from scripts.eval_miewid_xfeat import (
    DualQueryRecord,
    LocalScorePair,
    QueryCalRows,
    concat_fit_arrays,
    dual_pair_cases,
    identity_in_topk,
    pair_left_right_queries,
    score_dual_pairs,
    score_match_state_gates,
    score_merge_variants,
    summarize_local_scores,
    topk_hit,
    count_held_out_lr_pairs,
)
import numpy as np
import pandas as pd


def test_summarize_local_scores_separates_pos_neg_medians():
    pairs = [
        LocalScorePair(mnn=10, lg=40, hit=True),
        LocalScorePair(mnn=12, lg=50, hit=True),
        LocalScorePair(mnn=2, lg=5, hit=False),
        LocalScorePair(mnn=4, lg=7, hit=False),
    ]
    stats = summarize_local_scores(pairs)
    assert stats["n"] == 4
    assert stats["pos_rate"] == 0.5
    assert stats["mnn_pos_median"] == 11
    assert stats["mnn_neg_median"] == 3
    assert stats["lg_pos_median"] == 45
    assert stats["lg_neg_median"] == 6
    assert stats["corr"] > 0.9


def test_concat_fit_arrays_skips_one_query():
    rows = [
        QueryCalRows(
            global_scores=np.array([0.9, 0.1]),
            global_hits=np.array([1.0, 0.0]),
            mnn_scores=np.array([10.0]),
            mnn_hits=np.array([1.0]),
            lg_scores=np.array([4.0]),
            lg_hits=np.array([1.0]),
        ),
        QueryCalRows(
            global_scores=np.array([0.8, 0.2]),
            global_hits=np.array([1.0, 0.0]),
            mnn_scores=np.array([3.0]),
            mnn_hits=np.array([0.0]),
            lg_scores=np.array([1.0]),
            lg_hits=np.array([0.0]),
        ),
    ]
    md_s, md_h, loc_s, loc_h = concat_fit_arrays(rows, skip=0, local="mnn")
    assert np.array_equal(md_s, np.array([0.8, 0.2]))
    assert np.array_equal(md_h, np.array([1.0, 0.0]))
    assert np.array_equal(loc_s, np.array([3.0]))
    assert np.array_equal(loc_h, np.array([0.0]))
    _, _, lg_s, lg_h = concat_fit_arrays(rows, skip=1, local="lg")
    assert np.array_equal(lg_s, np.array([4.0]))
    assert np.array_equal(lg_h, np.array([1.0]))


def test_topk_hit_true_id_at_rank_five_is_top5_not_top1():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    candidate_indices = np.array([10, 11, 12, 13, 14, 15])
    identities = np.array(["other"] * 16, dtype=object)
    identities[14] = "true"
    assert not topk_hit(scores, candidate_indices, identities, "true", k=1)
    assert not topk_hit(scores, candidate_indices, identities, "true", k=4)
    assert topk_hit(scores, candidate_indices, identities, "true", k=5)


def test_identity_in_topk_counts_unique_rank():
    ranked = ["a", "b", "c", "d", "true", "e"]
    assert not identity_in_topk(ranked, "true", k=4)
    assert identity_in_topk(ranked, "true", k=5)
    assert not identity_in_topk([], "true", k=5)


def test_pair_left_right_queries_keeps_identities_with_both_sides():
    records = [
        DualQueryRecord("Song", "left", "Song", 0.8),
        DualQueryRecord("Song", "right", "Song", 0.7),
        DualQueryRecord("Maya", "left", "Maya", 0.6),
    ]
    pairs = pair_left_right_queries(records)
    assert len(pairs) == 1
    left, right = pairs[0]
    assert left.true_identity == "Song"
    assert left.side == "left"
    assert right.side == "right"


def test_score_dual_pairs_agree_hit_and_fallback():
    pairs = [
        (
            DualQueryRecord("Song", "left", "Song", 0.8),
            DualQueryRecord("Song", "right", "Song", 0.7),
        ),
        (
            DualQueryRecord("Maya", "left", "Maya", 0.9),
            DualQueryRecord("Maya", "right", "Other", 0.4),
        ),
        (
            DualQueryRecord("Bad", "left", "WrongA", 0.6),
            DualQueryRecord("Bad", "right", "WrongB", 0.5),
        ),
    ]
    stats = score_dual_pairs(pairs)
    assert stats["n_pairs"] == 3
    assert stats["agree_rate"] == 1 / 3
    assert stats["agree_only_top1"] == 1 / 3
    assert stats["fallback_top1"] == 2 / 3
    assert abs(stats["single_mean_top1"] - (1.0 + 0.5 + 0.0) / 3) < 1e-12
    assert stats["unique_top5_rate"] == 1 / 3
    assert stats["unique_top5_top1"] == 1 / 3
    assert stats["list_pred_top1"] == 1 / 3


def test_score_dual_pairs_unique_top5_rescues_rank1_disagreement():
    pairs = [
        (
            DualQueryRecord(
                "Alex",
                "left",
                "Alex",
                0.8,
                ("Alex", "Blake", "Cora", "Drew", "Eden"),
            ),
            DualQueryRecord(
                "Alex",
                "right",
                "Michael",
                0.7,
                ("Michael", "Alex", "Nico", "Omar", "Pat"),
            ),
        )
    ]
    stats = score_dual_pairs(pairs)
    assert stats["agree_only_top1"] == 0.0
    assert stats["unique_top5_rate"] == 1.0
    assert stats["unique_top5_top1"] == 1.0
    assert stats["list_pred_top1"] == 1.0


def test_dual_pair_cases_labels_disagree_and_unique_rescue():
    pairs = [
        (
            DualQueryRecord(
                "Alex",
                "left",
                "Alex",
                0.8,
                ("Alex", "Blake", "Cora", "Drew", "Eden"),
            ),
            DualQueryRecord(
                "Alex",
                "right",
                "Michael",
                0.7,
                ("Michael", "Alex", "Nico", "Omar", "Pat"),
            ),
        )
    ]
    cases = dual_pair_cases(pairs)
    assert cases[0]["true"] == "Alex"
    assert cases[0]["agreed"] is False
    assert cases[0]["left"] == "Alex"
    assert cases[0]["right"] == "Michael"
    assert cases[0]["unique"] == "Alex"
    assert cases[0]["fallback"] == "Alex"
    assert cases[0]["kind"] == "disagree_unique_hit"


def test_score_merge_variants_keeps_fallback_top1_and_reports_topk():
    pairs = [
        (
            DualQueryRecord(
                "Song",
                "left",
                "Song",
                0.8,
                ("Song", "Maya"),
            ),
            DualQueryRecord(
                "Song",
                "right",
                "Song",
                0.7,
                ("Song", "Nico"),
            ),
        ),
        (
            DualQueryRecord(
                "Maya",
                "left",
                "Maya",
                0.9,
                ("Maya", "Other"),
            ),
            DualQueryRecord(
                "Maya",
                "right",
                "Other",
                0.4,
                ("Other", "Maya"),
            ),
        ),
    ]
    stats = score_merge_variants(pairs)
    assert stats["merge_n_pairs"] == 2
    assert stats["merge_conf_k10_top1"] == 1.0
    assert stats["merge_conf_k10_top3"] == 1.0
    assert stats["merge_equal_k10_top1"] == 1.0
    assert stats["merge_agree_top1"] == 1.0
    assert stats["merge_disagree_top1"] == 1.0


def _side_record(
    true_id: str,
    side: str,
    top_id: str,
    *,
    fused: float,
    confidence: float,
    ranked: tuple[str, ...] | None = None,
) -> DualQueryRecord:
    names = ranked or (top_id,)
    ranked_sides = tuple(
        SideRankedIdentity(
            identity=name,
            rank=rank,
            fused_score=fused if rank == 1 else fused * 0.2,
            global_score=fused if rank == 1 else fused * 0.2,
            confidence=confidence if rank == 1 else 1.0 - confidence,
            above_threshold=fused >= 0.03 if rank == 1 else False,
        )
        for rank, name in enumerate(names, start=1)
    )
    return DualQueryRecord(
        true_identity=true_id,
        side=side,
        top_identity=top_id,
        confidence=confidence,
        ranked_identities=names,
        ranked_sides=ranked_sides,
    )


def test_score_match_state_gates_splits_single_and_pair():
    records = [
        _side_record("Song", "left", "Song", fused=0.08, confidence=0.8),
        _side_record("Song", "right", "Song", fused=0.07, confidence=0.75),
        _side_record("Maya", "left", "Wrong", fused=0.06, confidence=0.55),
        _side_record("Maya", "right", "Maya", fused=0.02, confidence=0.4),
        _side_record("Nico", "left", "Other", fused=0.01, confidence=0.3),
        _side_record("Nico", "right", "Other", fused=0.01, confidence=0.3),
    ]
    stats = score_match_state_gates(records, gallery_size=10)
    assert stats["single_n"] == 6
    assert stats["single_likely_n"] == 2
    assert stats["single_review_n"] == 1
    assert stats["single_none_n"] == 3
    assert stats["single_likely_wrong_n"] == 0
    assert stats["pair_n"] == 3
    assert stats["pair_likely_n"] == 1
    assert stats["pair_review_n"] == 1
    assert stats["pair_none_n"] == 1
    assert stats["pair_likely_wrong_n"] == 0
    assert stats["pair_agree_n"] == 2
    assert stats["pair_disagree_n"] == 1


def test_score_match_state_gates_counts_closed_set_false_accept():
    records = [
        _side_record("Song", "left", "Wrong", fused=0.09, confidence=0.85),
        _side_record("Song", "right", "Wrong", fused=0.08, confidence=0.8),
    ]
    stats = score_match_state_gates(records, gallery_size=10)
    assert stats["single_likely_n"] == 2
    assert stats["single_likely_wrong_n"] == 2
    assert stats["pair_likely_n"] == 1
    assert stats["pair_likely_wrong_n"] == 1


def test_identity_in_topk_top3_excludes_rank4():
    ranked = ["a", "b", "c", "true"]
    assert identity_in_topk(ranked, "true", k=3) is False
    assert identity_in_topk(ranked, "true", k=4) is True


def test_ranked_identities_max_pools_photos():
    from scripts.eval_miewid_xfeat import ranked_identities_from_scores

    scores = np.array([0.2, 0.9, 0.5, 0.8])
    candidate_indices = np.array([0, 1, 2, 3])
    identities = np.array(["b", "a", "b", "c"])
    ranked = ranked_identities_from_scores(scores, candidate_indices, identities)
    assert ranked == ["a", "c", "b"]


def test_miewid_shortlist_coverage_at_photo_fractions():
    from scripts.eval_miewid_xfeat import score_miewid_shortlist_fractions

    # 10 same-side photos; true turtle is the 5th-best photo.
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    candidate_indices = np.arange(10)
    identities = np.array(["x"] * 10, dtype=object)
    identities[4] = "true"
    hits = score_miewid_shortlist_fractions(
        scores,
        candidate_indices,
        identities,
        "true",
        fractions=(0.4, 0.5, 0.7),
    )
    assert hits[0.4] is False  # N=4, true at rank 5
    assert hits[0.5] is True  # N=5
    assert hits[0.7] is True


def test_count_held_out_lr_pairs_requires_both_query_sides():
    df = pd.DataFrame(
        {
            "identity": ["A", "A", "A", "A", "B", "B"],
            "orientation": ["left", "right", "left", "right", "left", "right"],
        }
    )
    counts = count_held_out_lr_pairs(df, seed=0)
    assert counts["n_identities"] == 2
    assert counts["n_held_out_lr_pairs"] == 1
