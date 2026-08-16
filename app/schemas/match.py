from uuid import UUID

from pydantic import BaseModel

from app.schemas.enums import TurtleSide


class MatchQueryOut(BaseModel):
    side: TurtleSide
    flipped: bool


class MatchCandidateOut(BaseModel):
    individual_id: UUID
    name: str
    species: str
    rank: int
    fused_score: float
    confidence: float
    global_score: float
    global_calibrated: float
    local_match: int
    local_calibrated: float
    matched_photo_id: UUID
    matched_photo_side: str
    above_threshold: bool


class MatchResultOut(BaseModel):
    method: str = "cal_shortlist"
    query: MatchQueryOut
    candidates: list[MatchCandidateOut]
    gallery_size: int
    shortlist_size: int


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


class DualMatchResultOut(BaseModel):
    method: str = "cal_shortlist_pair"
    photo_a: MatchResultOut
    photo_b: MatchResultOut
    agreed: bool
    individual_id: UUID | None = None
    name: str | None = None
    species: str | None = None
    confidence: float
