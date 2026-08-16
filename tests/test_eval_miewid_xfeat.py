from scripts.eval_miewid_xfeat import (
    DualQueryRecord,
    LocalScorePair,
    QueryCalRows,
    concat_fit_arrays,
    dual_pair_cases,
    identity_in_topk,
    pair_left_right_queries,
    score_dual_pairs,
    summarize_local_scores,
    topk_hit,
)
import numpy as np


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
