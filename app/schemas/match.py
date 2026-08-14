from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.enums import TurtleSide


class MatchQueryOut(BaseModel):
    side: TurtleSide
    flipped: bool


class MatchCandidateOut(BaseModel):
    individual_id: UUID
    rank: int
    fused_score: float
    md_score: float
    md_calibrated: float
    xfeat_match_count: int
    xfeat_calibrated: float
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
    md_score: float
    xfeat_match_count: int
    fused_score: float
    md_calibrated: float
    xfeat_calibrated: float
