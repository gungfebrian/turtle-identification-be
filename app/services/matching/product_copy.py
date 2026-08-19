"""Product copy for match_state banners, CTAs, and confirmation gates."""

from __future__ import annotations

from app.schemas.enums import MatchState, TurtleSide


def single_match_banner(state: MatchState, *, name: str | None = None) -> str:
    if state is MatchState.LIKELY_MATCH:
        label = name or "this turtle"
        return f"Best match: {label}"
    if state is MatchState.REVIEW:
        return "Possible matches — add other side"
    return "No strong match yet"


def single_primary_cta(
    state: MatchState,
    *,
    name: str | None = None,
    opposite_side: TurtleSide | None = None,
) -> str:
    if state is MatchState.LIKELY_MATCH:
        label = name or "this turtle"
        return f"Confirm {label}"
    side = "other" if opposite_side is None else opposite_side.value
    return f"Add {side} photo"


def pair_match_banner(
    *,
    agreed: bool,
    match_state: MatchState,
    name: str | None = None,
) -> str:
    if not agreed:
        return "Sides disagree"
    if match_state is MatchState.LIKELY_MATCH:
        label = name or "this turtle"
        return f"Both sides agree: {label}"
    if match_state is MatchState.REVIEW:
        return "Agree but weak evidence"
    return "Still no strong match"


def pair_primary_cta(
    *,
    agreed: bool,
    match_state: MatchState,
    name: str | None = None,
) -> str:
    if agreed and match_state is MatchState.LIKELY_MATCH:
        label = name or "this turtle"
        return f"Confirm {label}"
    if not agreed:
        return "Pick manually"
    if match_state is MatchState.REVIEW:
        return "Confirm with caution"
    return "New individual"


def allow_new_individual(
    *,
    has_pair_result: bool,
    pair_match_state: MatchState | None,
) -> bool:
    if not has_pair_result or pair_match_state is None:
        return False
    return pair_match_state is not MatchState.LIKELY_MATCH


def confidence_band_label(
    *,
    gallery_size: int,
    confidence_percent: int,
    above_threshold: bool,
) -> str:
    if gallery_size <= 1:
        return "Only turtle in gallery"
    if above_threshold and confidence_percent >= 70:
        return "High"
    if above_threshold and confidence_percent >= 40:
        return "Medium"
    return "Review"
