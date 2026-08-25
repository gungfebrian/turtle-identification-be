from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.schemas.enums import HealthStatus, MatchState, TurtleSide
from app.schemas.individuals import PhotoRefOut


class MatchQueryOut(BaseModel):
    side: TurtleSide
    flipped: bool


class MatchCandidateOut(BaseModel):
    individual_id: UUID
    name: str
    species: str
    profile_code: str | None = None
    rank: int
    fused_score: float
    confidence: float
    confidence_percent: int
    global_score: float
    global_calibrated: float
    local_match: int
    local_calibrated: float
    matched_photo_id: UUID
    matched_photo_side: str
    photo_url: str | None = None
    last_seen_date: datetime | None = None
    last_seen_location: str | None = None
    current_health_status: HealthStatus | None = None
    above_threshold: bool


class MatchResultOut(BaseModel):
    method: str = "cal_shortlist"
    query: MatchQueryOut
    candidates: list[MatchCandidateOut]
    gallery_size: int
    shortlist_size: int
    match_state: MatchState = MatchState.REVIEW
    has_match: bool = False


class SideEvidenceOut(BaseModel):
    rank: int | None = None
    fused_score: float | None = None
    confidence: float | None = None
    confidence_percent: int | None = None


class PairedCandidateOut(BaseModel):
    individual_id: UUID
    name: str
    species: str
    profile_code: str | None = None
    rank: int
    merge_rank_score: float
    confidence: float
    confidence_percent: int
    agreed: bool
    left: SideEvidenceOut
    right: SideEvidenceOut
    photos: dict[str, PhotoRefOut | None]
    last_seen_date: datetime | None = None
    last_seen_location: str | None = None
    current_health_status: HealthStatus | None = None


class CompareMatchIn(BaseModel):
    query_individual_id: UUID
    query_side: TurtleSide
    candidate_individual_id: UUID
    candidate_side: TurtleSide


class CompareMatchOut(BaseModel):
    global_score: float
    local_match: int
    fused_score: float
    global_calibrated: float
    local_calibrated: float


class OverlayPointOut(BaseModel):
    x: float
    y: float


class OverlayAnnotationOut(BaseModel):
    feature_id: str
    label: str
    score: float
    query: OverlayPointOut
    candidate: OverlayPointOut


class OverlayAnnotationsOut(BaseModel):
    version: int = 1
    side: TurtleSide
    candidate_individual_id: UUID
    candidate_side: TurtleSide
    annotations: list[OverlayAnnotationOut]


class DualMatchResultOut(BaseModel):
    method: str = "cal_shortlist_pair"
    photo_a: MatchResultOut
    photo_b: MatchResultOut
    agreed: bool
    individual_id: UUID | None = None
    name: str | None = None
    species: str | None = None
    confidence: float
    confidence_percent: int = 0
    candidates: list[PairedCandidateOut] = []
    match_state: MatchState = MatchState.REVIEW
    has_match: bool = False
