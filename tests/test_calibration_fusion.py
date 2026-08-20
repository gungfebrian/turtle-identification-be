"""Tests for isotonic calibration and CalShortlist fusion."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np

from app.schemas.enums import MatchState
from app.services.matching.fusion import (
    SideRankedIdentity,
    calibrated_shortlist_fusion_row,
    confidence_percent,
    dual_query_consensus,
    dual_query_prediction,
    dual_list_prediction,
    merge_paired_identities,
    public_candidates,
    rival_margin_share,
    shortlist_order,
    unique_topk_overlap,
)
from app.services.ml.calibration import (
    IsotonicCalibration,
    calibrate_scores,
    collect_calibration_pairs,
    fit_calibrator_bundle,
)


def test_dual_query_consensus_boosts_when_same_rank1():
    turtle_id = uuid4()
    agreed, individual_id, confidence = dual_query_consensus(turtle_id, 0.8, turtle_id, 0.75)
    assert agreed is True
    assert individual_id == turtle_id
    assert abs(confidence - (1.0 - 0.2 * 0.25)) < 1e-12


def test_dual_query_consensus_rejects_when_rank1_differs():
    agreed, individual_id, confidence = dual_query_consensus(uuid4(), 0.9, uuid4(), 0.9)
    assert agreed is False
    assert individual_id is None
    assert confidence == 0.0


def test_dual_query_consensus_rejects_when_either_rank1_missing():
    turtle_id = uuid4()
    agreed, _, confidence = dual_query_consensus(turtle_id, 0.9, None, 0.0)
    assert agreed is False
    assert confidence == 0.0


def test_dual_query_prediction_falls_back_to_higher_confidence_when_disagree():
    stronger = uuid4()
    weaker = uuid4()
    predicted, agreed, confidence = dual_query_prediction(stronger, 0.8, weaker, 0.4)
    assert agreed is False
    assert predicted == stronger
    assert confidence == 0.8


def test_unique_topk_overlap_picks_the_only_shared_turtle():
    alex = "Alex"
    overlap = unique_topk_overlap(
        [alex, "Blake", "Cora", "Drew", "Eden"],
        ["Michael", alex, "Nico", "Omar", "Pat"],
        k=5,
    )
    assert overlap == alex


def test_unique_topk_overlap_is_none_when_two_turtles_are_shared():
    overlap = unique_topk_overlap(
        ["Alex", "Blake", "Cora", "Drew", "Eden"],
        ["Alex", "Blake", "Nico", "Omar", "Pat"],
        k=5,
    )
    assert overlap is None


def test_dual_list_prediction_keeps_shared_rank1_when_top5_is_not_unique():
    picked = dual_list_prediction(
        ["Alex", "Blake", "Cora", "Drew", "Eden"],
        ["Alex", "Blake", "Nico", "Omar", "Pat"],
        k=5,
    )
    assert picked == "Alex"


def test_isotonic_calibration_maps_to_unit_interval():
    scores = np.array([0.2, 0.5, 0.8, 0.3, 0.9, 0.1])
    hits = np.array([0, 1, 1, 0, 1, 0], dtype=np.float64)
    cal = IsotonicCalibration()
    cal.fit(scores, hits)
    out = cal.predict(np.array([0.25, 0.85]))
    assert np.all(out >= 0.0)
    assert np.all(out <= 1.0 + 1e-6)


def test_rival_margin_share_compares_each_score_to_strongest_rival():
    share = rival_margin_share(np.array([0.08, 0.02, 0.01]))
    assert abs(float(share[0]) - 0.08 / 0.10) < 1e-12
    assert abs(float(share[1]) - 0.02 / 0.10) < 1e-12
    assert abs(float(share[2]) - 0.01 / 0.09) < 1e-12


def test_rival_margin_share_does_not_dilute_leader_with_shortlist_tail():
    pair = rival_margin_share(np.array([0.08, 0.02]))
    with_tail = rival_margin_share(np.array([0.08, 0.02, *[0.01] * 28]))
    assert abs(float(pair[0]) - float(with_tail[0])) < 1e-12
    assert abs(float(pair[0]) - 0.8) < 1e-12


def test_rival_margin_share_ignores_non_positive():
    share = rival_margin_share(np.array([0.04, -np.inf, 0.01]))
    assert abs(float(share[0]) - 0.04 / 0.05) < 1e-12
    assert share[1] == 0.0


def test_rival_margin_share_single_identity_is_one():
    share = rival_margin_share(np.array([0.04]))
    assert share.tolist() == [1.0]


def test_shortlist_order_respects_top_n():
    row = np.array([0.1, 0.9, 0.5, 0.7, 0.2])
    short, rest = shortlist_order(row, 2)
    assert short.tolist() == [1, 3]
    assert set(rest.tolist()) == {0, 2, 4}


def test_calibrated_shortlist_fusion_row_reranks_shortlist():
    md = np.array([0.1, 0.9, 0.4, 0.8, 0.2])
    cal_md = np.array([0.1, 0.7, 0.3, 0.6, 0.2])
    cal_xf = np.array([0.0, 0.2, 0.9, 0.8, 0.1])
    ranks, short, fused, _ = calibrated_shortlist_fusion_row(md, cal_md, cal_xf, top_n=3)
    assert len(short) == 3
    assert np.isfinite(ranks[short[0]])
    assert fused.shape == (3,)


def test_collect_calibration_pairs_labels_same_identity_and_skips_non_finite():
    similarity = np.array(
        [
            [1.0, 0.4, -np.inf],
            [0.2, 1.0, 0.9],
        ]
    )
    identity = np.array(["a", "a", "b"])
    scores, hits = collect_calibration_pairs(similarity, identity, np.array([0]))
    assert scores.tolist() == [1.0, 0.4]
    assert hits.tolist() == [1.0, 1.0]


def test_research_style_md_calibrator_does_not_zero_typical_opposite_profile_cosine():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.15, 0.70, 400)
    neg = rng.uniform(-0.05, 0.45, 1600)
    bundle = fit_calibrator_bundle(
        md_scores=np.concatenate([pos, neg]),
        md_hits=np.concatenate([np.ones(400), np.zeros(1600)]),
        xfeat_scores=np.concatenate([rng.uniform(5, 40, 1600), rng.uniform(80, 400, 400)]),
        xfeat_hits=np.concatenate([np.zeros(1600), np.ones(400)]),
    )
    md_at_023 = float(bundle.md.predict(np.array([0.23]))[0])
    xf_at_399 = float(bundle.xfeat.predict(np.array([399.0]))[0])
    assert md_at_023 > 0.05
    assert xf_at_399 > 0.8


def test_miewid_same_side_calibrator_ranks_pos_above_neg():
    path = Path("scripts/calibration_pairs/reunion_miewid_same_side.npz")
    if not path.is_file():
        return
    data = np.load(path)
    bundle = fit_calibrator_bundle(
        md_scores=data["md_scores"],
        md_hits=data["md_hits"],
        xfeat_scores=data["xfeat_scores"],
        xfeat_hits=data["xfeat_hits"],
    )
    pos_md = float(np.median(data["md_scores"][data["md_hits"] == 1]))
    neg_md = float(np.median(data["md_scores"][data["md_hits"] == 0]))
    pos_xf = float(np.median(data["xfeat_scores"][data["xfeat_hits"] == 1]))
    neg_xf = float(np.median(data["xfeat_scores"][data["xfeat_hits"] == 0]))
    assert float(bundle.md.predict(np.array([pos_md]))[0]) > float(
        bundle.md.predict(np.array([neg_md]))[0]
    )
    assert float(bundle.xfeat.predict(np.array([pos_xf]))[0]) > float(
        bundle.xfeat.predict(np.array([neg_xf]))[0]
    )


def test_same_side_calibrator_ranks_pos_above_neg():
    """Fit on all pairs like sides-matching Combined._fit_calibrators."""
    path = Path("scripts/calibration_pairs/reunion_miewid_same_side.npz")
    if not path.is_file():
        return
    data = np.load(path)
    bundle = fit_calibrator_bundle(
        md_scores=data["md_scores"],
        md_hits=data["md_hits"],
        xfeat_scores=data["xfeat_scores"],
        xfeat_hits=data["xfeat_hits"],
    )
    pos_md = float(np.median(data["md_scores"][data["md_hits"] == 1]))
    neg_md = float(np.median(data["md_scores"][data["md_hits"] == 0]))
    pos_xf = float(np.median(data["xfeat_scores"][data["xfeat_hits"] == 1]))
    neg_xf = float(np.median(data["xfeat_scores"][data["xfeat_hits"] == 0]))
    md_pos = float(bundle.md.predict(np.array([pos_md]))[0])
    md_neg = float(bundle.md.predict(np.array([neg_md]))[0])
    xf_pos = float(bundle.xfeat.predict(np.array([pos_xf]))[0])
    xf_neg = float(bundle.xfeat.predict(np.array([neg_xf]))[0])
    fused_pos = 0.5 * (md_pos + xf_pos)
    fused_neg = 0.5 * (md_neg + xf_neg)
    assert md_pos > md_neg
    assert xf_pos > xf_neg
    assert fused_pos > fused_neg


def test_reunion_heads_calibrator_ranks_research_score_bands():
    """Legacy opposite-profile npz (optional in repo)."""
    path = Path("scripts/calibration_pairs/reunion_heads.npz")
    if not path.is_file():
        return
    data = np.load(path)
    bundle = fit_calibrator_bundle(
        md_scores=data["md_scores"],
        md_hits=data["md_hits"],
        xfeat_scores=data["xfeat_scores"],
        xfeat_hits=data["xfeat_hits"],
    )
    md_pos = float(bundle.md.predict(np.array([0.38]))[0])
    md_neg = float(bundle.md.predict(np.array([0.17]))[0])
    xf_pos = float(bundle.xfeat.predict(np.array([641.0]))[0])
    xf_neg = float(bundle.xfeat.predict(np.array([370.0]))[0])
    fused_pos = 0.5 * (md_pos + xf_pos)
    fused_neg = 0.5 * (md_neg + xf_neg)
    assert md_pos > md_neg
    assert xf_pos > xf_neg
    assert fused_pos > fused_neg
    assert fused_pos < 0.15


def test_classify_match_state_requires_absolute_and_margin_gates():
    from app.services.matching.fusion import classify_match_state
    from app.schemas.enums import MatchState

    likely = classify_match_state(
        fused_score=0.05,
        confidence=0.8,
        gallery_size=10,
        abs_threshold=0.03,
        margin_threshold=0.7,
    )
    review = classify_match_state(
        fused_score=0.05,
        confidence=0.4,
        gallery_size=10,
        abs_threshold=0.03,
        margin_threshold=0.7,
    )
    none = classify_match_state(
        fused_score=0.01,
        confidence=0.3,
        gallery_size=10,
        abs_threshold=0.03,
        margin_threshold=0.7,
    )
    tiny_gallery = classify_match_state(
        fused_score=0.05,
        confidence=1.0,
        gallery_size=1,
        abs_threshold=0.03,
        margin_threshold=0.7,
    )
    assert likely is MatchState.LIKELY_MATCH
    assert review is MatchState.REVIEW
    assert none is MatchState.NO_RELIABLE_MATCH
    assert tiny_gallery is not MatchState.LIKELY_MATCH


def test_public_candidates_empties_only_no_reliable_match_when_enabled():
    ranked = ["song", "maya"]
    assert public_candidates(ranked, MatchState.NO_RELIABLE_MATCH, empty_on_no_reliable=True) == []
    assert public_candidates(ranked, MatchState.REVIEW, empty_on_no_reliable=True) == ranked
    assert public_candidates(ranked, MatchState.LIKELY_MATCH, empty_on_no_reliable=True) == ranked
    assert public_candidates(ranked, MatchState.NO_RELIABLE_MATCH, empty_on_no_reliable=False) == ranked
    assert confidence_percent(0.80) == 80
    assert confidence_percent(0.044 / 0.055) == 80
    assert confidence_percent(-0.2) == 0
    assert confidence_percent(1.4) == 100
    assert confidence_percent(0.804) == 80


def _side(
    identity: str,
    rank: int,
    *,
    fused: float,
    global_score: float = 0.8,
    confidence: float = 0.8,
    above_threshold: bool = True,
) -> SideRankedIdentity:
    return SideRankedIdentity(
        identity=identity,
        rank=rank,
        fused_score=fused,
        global_score=global_score,
        confidence=confidence,
        above_threshold=above_threshold,
    )


def test_merge_paired_identities_keeps_agreed_rank1_first():
    left = [
        _side("Song", 1, fused=0.08, confidence=0.8),
        _side("Maya", 2, fused=0.02, confidence=0.2),
    ]
    right = [
        _side("Song", 1, fused=0.07, confidence=0.75),
        _side("Nico", 2, fused=0.03, confidence=0.3),
    ]
    merged = merge_paired_identities(left, right)
    assert merged[0].identity == "Song"
    assert merged[0].agreed is True


def test_merge_paired_identities_disagreement_uses_stronger_rank1():
    left = [
        _side("Song", 1, fused=0.08, confidence=0.8),
        _side("Maya", 2, fused=0.02, confidence=0.2),
    ]
    right = [
        _side("Nico", 1, fused=0.04, confidence=0.4),
        _side("Song", 2, fused=0.03, confidence=0.3),
    ]
    merged = merge_paired_identities(left, right)
    assert merged[0].identity == "Song"
    assert merged[0].agreed is False


def test_merge_paired_identities_missing_side_contributes_zero_rrf():
    left = [
        _side("Song", 1, fused=0.08, confidence=0.8),
        _side("Maya", 2, fused=0.02, confidence=0.2),
    ]
    right = [
        _side("Song", 1, fused=0.07, confidence=0.75),
        _side("Nico", 2, fused=0.03, confidence=0.3),
    ]
    merged = merge_paired_identities(left, right, rrf_k=10)
    maya = next(item for item in merged if item.identity == "Maya")
    nico = next(item for item in merged if item.identity == "Nico")
    assert maya.merge_rank_score > 0
    assert nico.merge_rank_score > 0
    assert maya.identity != merged[0].identity


def test_merge_paired_identities_uses_equal_weights_when_both_below_threshold():
    left = [
        _side("Song", 1, fused=0.01, confidence=0.6, above_threshold=False),
        _side("Maya", 2, fused=0.005, confidence=0.4, above_threshold=False),
    ]
    right = [
        _side("Nico", 1, fused=0.01, confidence=0.55, above_threshold=False),
        _side("Maya", 2, fused=0.004, confidence=0.4, above_threshold=False),
    ]
    merged = merge_paired_identities(left, right, rrf_k=10, equal_weights=False)
    maya = next(item for item in merged if item.identity == "Maya")
    expected = 0.5 / (10 + 2) + 0.5 / (10 + 2)
    assert abs(maya.merge_rank_score - expected) < 1e-12


def test_merge_paired_identities_tie_break_is_stable_by_uuid_string():
    left = [
        _side("Song", 1, fused=0.08, confidence=0.8),
        _side("Aaa", 2, fused=0.02, global_score=0.1, confidence=0.2),
    ]
    right = [
        _side("Song", 1, fused=0.07, confidence=0.75),
        _side("Zzz", 2, fused=0.02, global_score=0.1, confidence=0.2),
    ]
    merged = merge_paired_identities(left, right)
    remainder = [item.identity for item in merged[1:]]
    assert remainder == sorted(remainder)


def test_calibrate_scores_preserves_non_finite():
    scores = np.array([0.5, np.inf, -np.inf, 0.3])
    cal = IsotonicCalibration()
    cal.fit(np.array([0.1, 0.9]), np.array([0.0, 1.0]))
    out = calibrate_scores(cal, scores.reshape(1, -1))
    assert np.isfinite(out[0, 0])
    assert not np.isfinite(out[0, 1])
    assert not np.isfinite(out[0, 2])
