"""Tests for match gallery filtering and MiewID + LighterGlue scoring."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F

from app.core.config import Settings
from app.models.turtle_photo import EMBEDDING_DIM
from app.repositories.gallery_repository import GalleryPhoto
from app.schemas.enums import HealthStatus, MatchState, TurtleSide
from app.schemas.match import MatchCandidateOut, MatchQueryOut, MatchResultOut
from app.services.matching.match_service import MatchService
from app.services.ml.calibration import fit_calibrator_bundle


def _photo(side: str, *, embedding: np.ndarray | None = None) -> GalleryPhoto:
    if embedding is None:
        embedding = np.zeros(EMBEDDING_DIM, dtype=np.float64)
    return GalleryPhoto(
        photo_id=uuid4(),
        turtle_id=uuid4(),
        side=side,
        storage_key=f"individuals/{uuid4()}/{side}.webp",
        embedding=embedding,
        name="Song",
        species="green",
    )


def test_filter_same_side_gallery_keeps_query_side_only():
    gallery = [_photo("left"), _photo("right"), _photo("left")]
    filtered = MatchService.filter_same_side_gallery(gallery, TurtleSide.LEFT)
    assert len(filtered) == 2
    assert all(photo.side == "left" for photo in filtered)


def test_match_query_uses_miewid_and_lighterglue(tmp_path: Path):
    calibrator_dir = tmp_path / "cal"
    bundle = fit_calibrator_bundle(
        md_scores=np.array([0.1, 0.9]),
        md_hits=np.array([0.0, 1.0]),
        xfeat_scores=np.array([50.0, 200.0]),
        xfeat_hits=np.array([0.0, 1.0]),
    )
    bundle.save(calibrator_dir)

    query_vec = F.normalize(torch.ones(EMBEDDING_DIM), dim=0)
    hit_emb = query_vec.detach().cpu().numpy().astype(np.float64)
    miss_emb = F.normalize(torch.arange(EMBEDDING_DIM, dtype=torch.float32), dim=0)
    miss_emb = miss_emb.detach().cpu().numpy().astype(np.float64)

    hit = _photo("left", embedding=hit_emb)
    miss = _photo("left", embedding=miss_emb)

    registry = MagicMock()
    registry.xfeat.device = torch.device("cpu")
    registry.miewid.encode_path.return_value = query_vec
    registry.xfeat.extract_features.return_value = object()
    registry.xfeat.match_count_lighterglue.return_value = 180
    registry.xfeat.match_count.side_effect = AssertionError("MNN matcher must not run")

    settings = Settings(
        calibrator_dir=str(calibrator_dir),
        xfeat_cache_root=str(tmp_path / "xfeat"),
        match_query_flip=False,
        match_shortlist_fraction=1.0,
        match_min_fused_score=0.0,
    )
    service = MatchService(MagicMock(), settings, registry)
    service._gallery_repo = MagicMock()
    service._gallery_repo.list_indexed_photos.return_value = [hit, miss]
    service._individual_repo = MagicMock()
    service._individual_repo.list_by_ids.return_value = []
    service._log_repo = MagicMock()
    service._log_repo.latest_for_turtles.return_value = {}
    query_path = tmp_path / "query.jpg"
    query_path.write_bytes(b"fake")
    service._storage.absolute_path = lambda key: query_path
    service._xfeat_cache = MagicMock()
    service._xfeat_cache.get_or_extract.return_value = object()

    result = service.match_query_photo(
        query_path=query_path,
        query_side=TurtleSide.LEFT,
        limit=5,
    )

    registry.miewid.encode_path.assert_called_once()
    assert registry.xfeat.match_count_lighterglue.call_count == 2
    registry.xfeat.match_count.assert_not_called()
    assert result.candidates[0].matched_photo_id == hit.photo_id
    assert result.candidates[0].name == "Song"
    assert result.candidates[0].global_score > result.candidates[1].global_score
    assert result.candidates[0].local_match == 180
    assert result.candidates[0].confidence > result.candidates[1].confidence
    assert abs(result.candidates[0].confidence + result.candidates[1].confidence - 1.0) < 1e-9
    assert result.candidates[0].confidence_percent == int(round(result.candidates[0].confidence * 100))
    assert result.match_state.value in {"likely_match", "review", "no_reliable_match"}
    assert result.has_match is (result.match_state.value == "likely_match")
    payload = result.candidates[0].model_dump()
    assert "global_score" in payload
    assert "local_match" in payload
    assert "md_score" not in payload
    assert "xfeat_match_count" not in payload


def _scored_match_service(tmp_path: Path, **settings_kw) -> tuple[MatchService, Path]:
    calibrator_dir = tmp_path / "cal"
    bundle = fit_calibrator_bundle(
        md_scores=np.array([0.1, 0.9]),
        md_hits=np.array([0.0, 1.0]),
        xfeat_scores=np.array([50.0, 200.0]),
        xfeat_hits=np.array([0.0, 1.0]),
    )
    bundle.save(calibrator_dir)

    query_vec = F.normalize(torch.ones(EMBEDDING_DIM), dim=0)
    hit_emb = query_vec.detach().cpu().numpy().astype(np.float64)
    miss_emb = F.normalize(torch.arange(EMBEDDING_DIM, dtype=torch.float32), dim=0)
    miss_emb = miss_emb.detach().cpu().numpy().astype(np.float64)

    hit = _photo("left", embedding=hit_emb)
    miss = _photo("left", embedding=miss_emb)
    shared_turtle_id = hit.turtle_id
    hit_right = GalleryPhoto(
        photo_id=uuid4(),
        turtle_id=shared_turtle_id,
        side="right",
        storage_key=f"individuals/{shared_turtle_id}/right.webp",
        embedding=hit_emb,
        name="Song",
        species="green",
    )
    miss_right = _photo("right", embedding=miss_emb)

    registry = MagicMock()
    registry.xfeat.device = torch.device("cpu")
    registry.miewid.encode_path.return_value = query_vec
    registry.miewid.encode_paths.return_value = [query_vec, query_vec]
    registry.xfeat.extract_features.return_value = object()
    registry.xfeat.extract_features_paths.return_value = [object(), object()]
    registry.xfeat.match_count_lighterglue.return_value = 180

    settings = Settings(
        calibrator_dir=str(calibrator_dir),
        xfeat_cache_root=str(tmp_path / "xfeat"),
        match_query_flip=False,
        match_shortlist_fraction=1.0,
        **settings_kw,
    )
    service = MatchService(MagicMock(), settings, registry)
    service._gallery_repo = MagicMock()
    service._gallery_repo.list_indexed_photos.return_value = [hit, miss, hit_right, miss_right]
    service._individual_repo = MagicMock()
    service._individual_repo.list_by_ids.return_value = []
    service._log_repo = MagicMock()
    service._log_repo.latest_for_turtles.return_value = {}
    query_path = tmp_path / "query.jpg"
    query_path.write_bytes(b"fake")
    service._storage.absolute_path = lambda key: query_path
    service._xfeat_cache = MagicMock()
    service._xfeat_cache.get_or_extract.return_value = object()
    return service, query_path


def test_match_query_empties_candidates_on_no_reliable_match(tmp_path: Path):
    service, query_path = _scored_match_service(
        tmp_path,
        match_min_fused_score=1.0,
        match_margin_threshold=1.0,
    )
    result = service.match_query_photo(
        query_path=query_path,
        query_side=TurtleSide.LEFT,
        limit=5,
    )
    assert result.match_state is MatchState.NO_RELIABLE_MATCH
    assert result.has_match is False
    assert result.candidates == []
    assert result.gallery_size == 2


def test_match_query_keeps_candidates_when_empty_flag_off(tmp_path: Path):
    service, query_path = _scored_match_service(
        tmp_path,
        match_min_fused_score=1.0,
        match_margin_threshold=1.0,
        match_empty_candidates_on_no_reliable_match=False,
    )
    result = service.match_query_photo(
        query_path=query_path,
        query_side=TurtleSide.LEFT,
        limit=5,
    )
    assert result.match_state is MatchState.NO_RELIABLE_MATCH
    assert len(result.candidates) >= 1


def test_match_query_pair_empties_all_candidate_lists_on_no_reliable_match(tmp_path: Path):
    service, query_path = _scored_match_service(
        tmp_path,
        match_min_fused_score=1.0,
        match_margin_threshold=1.0,
    )
    out = service.match_query_photo_pair(
        query_path_a=query_path,
        query_side_a=TurtleSide.LEFT,
        query_path_b=query_path,
        query_side_b=TurtleSide.RIGHT,
        limit=3,
    )
    assert out.match_state is MatchState.NO_RELIABLE_MATCH
    assert out.has_match is False
    assert out.candidates == []
    assert out.photo_a.candidates == []
    assert out.photo_b.candidates == []


def _candidate(
    *,
    turtle_id,
    name: str = "Song",
    confidence: float = 0.8,
    rank: int = 1,
) -> MatchCandidateOut:
    return MatchCandidateOut(
        individual_id=turtle_id,
        name=name,
        species="green",
        rank=rank,
        fused_score=0.05,
        confidence=confidence,
        confidence_percent=int(round(min(max(confidence, 0.0), 1.0) * 100)),
        global_score=0.8,
        global_calibrated=0.1,
        local_match=200,
        local_calibrated=0.05,
        matched_photo_id=uuid4(),
        matched_photo_side="left",
        above_threshold=True,
    )


def _match_result(candidates: list[MatchCandidateOut]) -> MatchResultOut:
    return MatchResultOut(
        query=MatchQueryOut(side=TurtleSide.LEFT, flipped=False),
        candidates=candidates,
        gallery_size=10,
        shortlist_size=4,
    )


def test_combine_dual_matches_agrees_when_rank1_is_same_turtle():
    turtle_id = uuid4()
    photo_a = _match_result([_candidate(turtle_id=turtle_id, confidence=0.8)])
    photo_b = _match_result([_candidate(turtle_id=turtle_id, confidence=0.75)])
    out = MatchService.combine_dual_matches(photo_a, photo_b)
    assert out.agreed is True
    assert out.individual_id == turtle_id
    assert out.name == "Song"
    assert out.species == "green"
    assert abs(out.confidence - 0.95) < 1e-12


def test_combine_dual_matches_uses_higher_confidence_rank1_when_sides_disagree():
    song = uuid4()
    photo_a = _match_result([_candidate(turtle_id=song, name="Song", confidence=0.8)])
    photo_b = _match_result([_candidate(turtle_id=uuid4(), name="Maya", confidence=0.4)])
    out = MatchService.combine_dual_matches(photo_a, photo_b)
    assert out.agreed is False
    assert out.individual_id == song
    assert out.name == "Song"
    assert out.confidence == 0.8


def test_combine_dual_matches_ignores_unique_top5_when_rank1_differs():
    mei_mei = uuid4()
    chouchen = uuid4()
    photo_a = _match_result(
        [
            _candidate(turtle_id=mei_mei, name="Mei Mei", confidence=0.9, rank=1),
            _candidate(turtle_id=chouchen, name="Chouchen", confidence=0.2, rank=2),
        ]
    )
    photo_b = _match_result(
        [
            _candidate(turtle_id=uuid4(), name="Atuin", confidence=0.4, rank=1),
            _candidate(turtle_id=chouchen, name="Chouchen", confidence=0.3, rank=2),
        ]
    )
    out = MatchService.combine_dual_matches(photo_a, photo_b)
    assert out.agreed is False
    assert out.individual_id == mei_mei
    assert out.name == "Mei Mei"
    assert out.confidence == 0.9


def test_combine_dual_matches_keeps_rank1_when_top5_shares_two_names():
    alex = uuid4()
    blake = uuid4()
    photo_a = _match_result(
        [
            _candidate(turtle_id=alex, name="Alex", confidence=0.8, rank=1),
            _candidate(turtle_id=blake, name="Blake", confidence=0.2, rank=2),
        ]
    )
    photo_b = _match_result(
        [
            _candidate(turtle_id=alex, name="Alex", confidence=0.75, rank=1),
            _candidate(turtle_id=blake, name="Blake", confidence=0.3, rank=2),
        ]
    )
    out = MatchService.combine_dual_matches(photo_a, photo_b)
    assert out.agreed is True
    assert out.individual_id == alex
    assert out.confidence_percent == 95
    assert out.match_state is MatchState.LIKELY_MATCH
    assert out.has_match is True
    assert [item.individual_id for item in out.candidates] == [alex, blake]
    assert out.candidates[0].rank == 1
    assert out.candidates[0].confidence_percent >= out.candidates[1].confidence_percent


def test_combine_dual_matches_disagreement_keeps_stronger_rank1_first():
    song = uuid4()
    maya = uuid4()
    photo_a = _match_result(
        [
            _candidate(turtle_id=song, name="Song", confidence=0.8, rank=1),
            _candidate(turtle_id=maya, name="Maya", confidence=0.2, rank=2),
        ]
    )
    photo_b = _match_result(
        [
            _candidate(turtle_id=maya, name="Maya", confidence=0.4, rank=1),
            _candidate(turtle_id=song, name="Song", confidence=0.3, rank=2),
        ]
    )
    out = MatchService.combine_dual_matches(photo_a, photo_b)
    assert out.agreed is False
    assert out.individual_id == song
    assert out.candidates[0].individual_id == song
    assert out.match_state is MatchState.LIKELY_MATCH


def test_combine_dual_matches_agreement_is_review_if_one_side_below_threshold():
    turtle_id = uuid4()
    weak = _candidate(turtle_id=turtle_id, confidence=0.8, rank=1)
    weak = weak.model_copy(update={"above_threshold": False, "fused_score": 0.01})
    photo_a = _match_result([weak])
    photo_b = _match_result([_candidate(turtle_id=turtle_id, confidence=0.75, rank=1)])
    out = MatchService.combine_dual_matches(photo_a, photo_b)
    assert out.agreed is True
    assert out.match_state is MatchState.REVIEW
    assert out.has_match is False


def test_enrich_candidates_adds_profile_and_last_seen():
    turtle_id = uuid4()
    settings = Settings(calibrator_dir=".", xfeat_cache_root=".")
    service = MatchService(MagicMock(), settings, MagicMock())
    seen_at = datetime(2026, 8, 10, 7, 0, tzinfo=UTC)
    photo = MagicMock()
    photo.meta_deleted_at = None
    photo.side = "left"
    photo.capture_date = seen_at
    profile = MagicMock()
    profile.id = turtle_id
    profile.profile_code = "000042"
    profile.name = "Song"
    profile.species = "green"
    profile.current_health_status = "scarred"
    profile.photos = [photo]
    service._individual_repo = MagicMock()
    service._individual_repo.list_by_ids.return_value = [profile]
    log = MagicMock()
    log.timestamp = seen_at
    log.place_name = "Kuta beach"
    service._log_repo = MagicMock()
    service._log_repo.latest_for_turtles.return_value = {turtle_id: log}

    out = service._enrich_candidates([_candidate(turtle_id=turtle_id)])
    assert out[0].profile_code == "000042"
    assert out[0].current_health_status is HealthStatus.SCARRED
    assert out[0].last_seen_date == seen_at
    assert out[0].last_seen_location == "Kuta beach"
    assert out[0].photo_url == f"/api/v1/individuals/{turtle_id}/photos/left"
