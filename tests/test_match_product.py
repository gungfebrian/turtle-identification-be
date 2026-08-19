from app.schemas.enums import MatchState, TurtleSide
from app.services.matching.product_copy import (
    allow_new_individual,
    confidence_band_label,
    pair_match_banner,
    pair_primary_cta,
    single_match_banner,
    single_primary_cta,
)


def test_single_match_banner_and_cta():
    assert single_match_banner(MatchState.LIKELY_MATCH, name="Song") == "Best match: Song"
    assert single_match_banner(MatchState.REVIEW) == "Possible matches — add other side"
    assert single_match_banner(MatchState.NO_RELIABLE_MATCH) == "No strong match yet"
    assert single_primary_cta(MatchState.LIKELY_MATCH, name="Song") == "Confirm Song"
    assert single_primary_cta(MatchState.REVIEW, opposite_side=TurtleSide.RIGHT) == "Add right photo"
    assert (
        single_primary_cta(MatchState.NO_RELIABLE_MATCH, opposite_side=TurtleSide.LEFT)
        == "Add left photo"
    )


def test_pair_match_banner_never_preselects_on_disagree():
    assert (
        pair_match_banner(agreed=True, match_state=MatchState.LIKELY_MATCH, name="Song")
        == "Both sides agree: Song"
    )
    assert (
        pair_match_banner(agreed=True, match_state=MatchState.REVIEW, name="Song")
        == "Agree but weak evidence"
    )
    assert (
        pair_match_banner(agreed=False, match_state=MatchState.LIKELY_MATCH, name="Song")
        == "Sides disagree"
    )
    assert (
        pair_match_banner(agreed=False, match_state=MatchState.NO_RELIABLE_MATCH)
        == "Sides disagree"
    )
    assert pair_match_banner(agreed=True, match_state=MatchState.NO_RELIABLE_MATCH) == (
        "Still no strong match"
    )


def test_new_individual_only_after_paired_not_likely_match():
    assert allow_new_individual(has_pair_result=False, pair_match_state=None) is False
    assert (
        allow_new_individual(has_pair_result=True, pair_match_state=MatchState.LIKELY_MATCH)
        is False
    )
    assert allow_new_individual(has_pair_result=True, pair_match_state=MatchState.REVIEW) is True
    assert (
        allow_new_individual(
            has_pair_result=True,
            pair_match_state=MatchState.NO_RELIABLE_MATCH,
        )
        is True
    )
    assert pair_primary_cta(
        agreed=True,
        match_state=MatchState.NO_RELIABLE_MATCH,
        name="Song",
    ) == "New individual"
    assert pair_primary_cta(
        agreed=True,
        match_state=MatchState.LIKELY_MATCH,
        name="Song",
    ) == "Confirm Song"
    assert pair_primary_cta(
        agreed=False,
        match_state=MatchState.REVIEW,
        name="Song",
    ) == "Pick manually"


def test_confidence_band_is_separation_not_probability():
    assert confidence_band_label(gallery_size=1, confidence_percent=100, above_threshold=True) == (
        "Only turtle in gallery"
    )
    assert confidence_band_label(gallery_size=10, confidence_percent=80, above_threshold=True) == (
        "High"
    )
    assert confidence_band_label(gallery_size=10, confidence_percent=50, above_threshold=True) == (
        "Medium"
    )
    assert confidence_band_label(gallery_size=10, confidence_percent=80, above_threshold=False) == (
        "Review"
    )
    assert confidence_band_label(gallery_size=10, confidence_percent=20, above_threshold=True) == (
        "Review"
    )
