"""A CalShortlist identification: MiewID shortlist → XFeat LighterGlue → calibrated fusion."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import CalibratorNotConfiguredError, EmptyGalleryError, PhotoNotFoundError
from app.core.ml_state import ModelRegistry
from app.repositories.gallery_repository import GalleryPhoto, GalleryRepository
from app.repositories.individual_repository import IndividualRepository
from app.repositories.log_repository import LogRepository
from app.schemas.enums import HealthStatus, MatchState, TurtleSide
from app.schemas.individuals import PhotoRefOut
from app.schemas.match import (
    CompareMatchOut,
    DualMatchResultOut,
    MatchCandidateOut,
    MatchQueryOut,
    MatchResultOut,
    OverlayAnnotationsOut,
    OverlayAnnotationOut,
    OverlayPointOut,
    PairedCandidateOut,
    SideEvidenceOut,
)
from app.services.matching.fusion import (
    SideRankedIdentity,
    calibrated_shortlist_fusion_row,
    classify_match_state,
    classify_paired_match_state,
    confidence_percent,
    dual_query_prediction,
    merge_paired_identities,
    public_candidates,
    rival_margin_share,
    shortlist_order,
)
from app.services.ml.calibration import CalibratorBundle, calibrate_scores
from app.services.ml.xfeat_cache import XFeatCache
from app.services.ml.xfeat_matcher import XFeatImageFeatures, load_xfeat_image
from app.services.ml.xfeat_viz import canvas_png_bytes, draw_xfeat_threads
from app.services.photo_storage import PhotoStorage


@dataclass(frozen=True)
class _ScoredPhoto:
    gallery_index: int
    photo: GalleryPhoto
    global_score: float
    local_match: float
    global_calibrated: float
    local_calibrated: float
    fused_score: float


class MatchService:
    METHOD = "cal_shortlist"

    @staticmethod
    def filter_same_side_gallery(
        gallery: list[GalleryPhoto],
        query_side: TurtleSide,
    ) -> list[GalleryPhoto]:
        """Keep gallery photos on the same profile side as the query."""
        return [photo for photo in gallery if photo.side == query_side.value]

    def __init__(
        self,
        db: Session,
        settings: Settings,
        registry: ModelRegistry,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._gallery_repo = GalleryRepository(db)
        self._individual_repo = IndividualRepository(db)
        self._log_repo = LogRepository(db)
        self._storage = PhotoStorage(settings)
        self._xfeat_cache = XFeatCache(Path(settings.xfeat_cache_root), registry.xfeat)
        self._calibrators = CalibratorBundle.load(Path(settings.calibrator_dir))

    def match_query_photo(
        self,
        *,
        query_path: Path,
        query_side: TurtleSide,
        limit: int,
        empty_on_no_reliable: bool | None = None,
        _gallery: list[GalleryPhoto] | None = None,
        _query_embedding: np.ndarray | None = None,
        _query_features: XFeatImageFeatures | None = None,
    ) -> MatchResultOut:
        if self._calibrators is None:
            raise CalibratorNotConfiguredError(
                f"Calibrators missing in {self._settings.calibrator_dir}; "
                "run scripts/fit_miewid_calibrators.py"
            )

        gallery = _gallery if _gallery is not None else self._gallery_repo.list_indexed_photos()
        if not gallery:
            raise EmptyGalleryError()

        gallery = self.filter_same_side_gallery(gallery, query_side)
        if not gallery:
            raise EmptyGalleryError()

        flip = self._settings.match_query_flip
        query_embedding = _query_embedding
        if query_embedding is None:
            query_embedding = (
                self._registry.miewid.encode_path(query_path, flip=flip).detach().cpu().numpy()
            )

        gallery_matrix = np.stack([photo.embedding for photo in gallery], axis=0)
        global_scores = gallery_matrix @ query_embedding.astype(np.float64)

        n_gallery = len(gallery)
        shortlist_n = max(1, round(self._settings.match_shortlist_fraction * n_gallery))
        shortlist_n = min(shortlist_n, n_gallery)

        global_row = global_scores.reshape(1, -1)
        local_row = np.full((1, n_gallery), -np.inf, dtype=np.float64)

        query_features = _query_features or self._registry.xfeat.extract_features(query_path, flip=flip)
        short_indices, _ = shortlist_order(global_row[0], shortlist_n)
        shortlist: list[tuple[int, GalleryPhoto, Path]] = []
        for idx in short_indices:
            photo = gallery[int(idx)]
            image_path = self._storage.absolute_path(photo.storage_key)
            shortlist.append((int(idx), photo, image_path))

        def local_score(item: tuple[int, GalleryPhoto, Path]) -> tuple[int, float]:
            idx, photo, image_path = item
            db_features = self._xfeat_cache.get_or_extract(photo.photo_id, image_path, flip=False)
            score = self._registry.xfeat.match_count_lighterglue(query_features, db_features)
            return idx, float(score)

        # CPU inference releases the GIL, so independent shortlist comparisons can
        # run concurrently. Accelerators already schedule kernels asynchronously;
        # sharing their model across Python threads adds overhead and memory pressure.
        workers = min(self._settings.match_parallel_workers, len(shortlist))
        device_type = self._registry.xfeat.device.type
        if device_type == "cpu" and workers > 1:
            self._registry.xfeat.prepare_lighterglue()
            with ThreadPoolExecutor(max_workers=workers) as executor:
                scores = executor.map(local_score, shortlist)
                for idx, score in scores:
                    local_row[0, idx] = score
        elif device_type in {"mps", "cuda"}:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                cached = list(executor.map(lambda item: self._xfeat_cache.load(item[1].photo_id), shortlist))
            features = []
            for item, value in zip(shortlist, cached, strict=True):
                _, photo, image_path = item
                features.append(
                    value
                    if value is not None
                    else self._xfeat_cache.get_or_extract(photo.photo_id, image_path, flip=False)
                )
            scores = self._registry.xfeat.match_counts_lighterglue(
                query_features,
                features,
                batch_size=self._settings.xfeat_lighterglue_batch_size,
            )
            for (idx, _, _), score in zip(shortlist, scores, strict=True):
                local_row[0, idx] = float(score)
        else:
            for item in shortlist:
                idx, score = local_score(item)
                local_row[0, idx] = score

        cal_global = calibrate_scores(self._calibrators.md, global_row)
        cal_local = calibrate_scores(self._calibrators.xfeat, local_row)

        rank_scores, short, fused_short, _rest = calibrated_shortlist_fusion_row(
            global_row[0],
            cal_global[0],
            cal_local[0],
            shortlist_n,
        )

        scored: list[_ScoredPhoto] = []
        for local_i, gallery_idx in enumerate(short):
            idx = int(gallery_idx)
            scored.append(
                _ScoredPhoto(
                    gallery_index=idx,
                    photo=gallery[idx],
                    global_score=float(global_row[0, idx]),
                    local_match=float(local_row[0, idx]),
                    global_calibrated=float(cal_global[0, idx]),
                    local_calibrated=float(cal_local[0, idx]),
                    fused_score=float(fused_short[local_i]),
                )
            )

        by_individual: dict[UUID, _ScoredPhoto] = {}
        for item in scored:
            existing = by_individual.get(item.photo.turtle_id)
            if existing is None or item.fused_score > existing.fused_score:
                by_individual[item.photo.turtle_id] = item

        ranked = sorted(by_individual.values(), key=lambda x: (-x.fused_score, -x.global_score))
        shares = rival_margin_share(np.array([item.fused_score for item in ranked], dtype=np.float64))
        threshold = self._settings.match_min_fused_score
        candidates: list[MatchCandidateOut] = []
        for rank, (item, confidence) in enumerate(zip(ranked, shares, strict=True), start=1):
            candidates.append(
                MatchCandidateOut(
                    individual_id=item.photo.turtle_id,
                    name=item.photo.name,
                    species=item.photo.species,
                    rank=rank,
                    fused_score=item.fused_score,
                    confidence=float(confidence),
                    confidence_percent=confidence_percent(float(confidence)),
                    global_score=item.global_score,
                    global_calibrated=item.global_calibrated,
                    local_match=int(item.local_match),
                    local_calibrated=item.local_calibrated,
                    matched_photo_id=item.photo.photo_id,
                    matched_photo_side=item.photo.side,
                    photo_url=f"/api/v1/individuals/{item.photo.turtle_id}/photos/{item.photo.side}",
                    above_threshold=item.fused_score >= threshold,
                )
            )
        displayed = candidates[:limit]
        displayed = self._enrich_candidates(displayed)
        top = candidates[0] if candidates else None
        state = classify_match_state(
            fused_score=0.0 if top is None else top.fused_score,
            confidence=0.0 if top is None else top.confidence,
            gallery_size=n_gallery,
            abs_threshold=self._settings.match_min_fused_score,
            margin_threshold=self._settings.match_margin_threshold,
        )
        displayed = public_candidates(
            displayed,
            state,
            empty_on_no_reliable=empty_on_no_reliable
            if empty_on_no_reliable is not None
            else self._settings.match_empty_candidates_on_no_reliable_match,
        )

        return MatchResultOut(
            method=self.METHOD,
            query=MatchQueryOut(side=query_side, flipped=flip),
            candidates=displayed,
            gallery_size=n_gallery,
            shortlist_size=shortlist_n,
            match_state=state,
            has_match=state is MatchState.LIKELY_MATCH,
        )

    @staticmethod
    def combine_dual_matches(
        photo_a: MatchResultOut,
        photo_b: MatchResultOut,
        *,
        abs_threshold: float = 0.03,
        margin_threshold: float = 0.7,
        pair_disagree_min_fused_score: float = 0.05,
    ) -> DualMatchResultOut:
        top_a = photo_a.candidates[0] if photo_a.candidates else None
        top_b = photo_b.candidates[0] if photo_b.candidates else None
        picked, agreed, confidence = dual_query_prediction(
            None if top_a is None else top_a.individual_id,
            0.0 if top_a is None else top_a.confidence,
            None if top_b is None else top_b.individual_id,
            0.0 if top_b is None else top_b.confidence,
        )
        by_id: dict[UUID, MatchCandidateOut] = {item.individual_id: item for item in photo_a.candidates}
        for item in photo_b.candidates:
            by_id.setdefault(item.individual_id, item)
        left_list, right_list, left_map, right_map = _merge_inputs(photo_a, photo_b)
        merged = merge_paired_identities(
            [_side_ranked(item) for item in left_list],
            [_side_ranked(item) for item in right_list],
        )
        paired: list[PairedCandidateOut] = []
        for item in merged:
            source = by_id[UUID(item.identity)]
            left_src = left_map.get(source.individual_id)
            right_src = right_map.get(source.individual_id)
            paired.append(
                PairedCandidateOut(
                    individual_id=source.individual_id,
                    name=source.name,
                    species=source.species,
                    profile_code=source.profile_code,
                    rank=item.rank,
                    merge_rank_score=item.merge_rank_score,
                    confidence=item.confidence,
                    confidence_percent=item.confidence_percent,
                    agreed=item.agreed,
                    left=_side_evidence(item.left_rank, item.left_fused, left_src),
                    right=_side_evidence(item.right_rank, item.right_fused, right_src),
                    photos={"left": None, "right": None},
                    last_seen_date=source.last_seen_date,
                    last_seen_location=source.last_seen_location,
                    current_health_status=source.current_health_status,
                )
            )
        gallery_size = max(photo_a.gallery_size, photo_b.gallery_size)
        if picked is None:
            return DualMatchResultOut(
                photo_a=photo_a,
                photo_b=photo_b,
                agreed=False,
                confidence=0.0,
                confidence_percent=0,
                candidates=paired,
                match_state=MatchState.NO_RELIABLE_MATCH,
                has_match=False,
            )
        winner = top_a if top_a is not None and top_a.individual_id == picked else top_b
        state = _paired_match_state(
            agreed=agreed,
            confidence=confidence,
            top_a=top_a,
            top_b=top_b,
            gallery_size=gallery_size,
            abs_threshold=abs_threshold,
            margin_threshold=margin_threshold,
            pair_disagree_min_fused_score=pair_disagree_min_fused_score,
        )
        return DualMatchResultOut(
            photo_a=photo_a,
            photo_b=photo_b,
            agreed=agreed,
            individual_id=picked,
            name=None if winner is None else winner.name,
            species=None if winner is None else winner.species,
            confidence=confidence,
            confidence_percent=confidence_percent(confidence),
            candidates=paired,
            match_state=state,
            has_match=state is MatchState.LIKELY_MATCH,
        )

    def match_query_photo_pair(
        self,
        *,
        query_path_a: Path,
        query_side_a: TurtleSide,
        query_path_b: Path,
        query_side_b: TurtleSide,
        limit: int,
    ) -> DualMatchResultOut:
        gallery = self._gallery_repo.list_indexed_photos()
        flip = self._settings.match_query_flip
        embeddings = self._registry.miewid.encode_paths([query_path_a, query_path_b], flip=flip)
        features = self._registry.xfeat.extract_features_paths([query_path_a, query_path_b], flip=flip)
        photo_a = self.match_query_photo(
            query_path=query_path_a,
            query_side=query_side_a,
            limit=max(limit, 10_000),
            empty_on_no_reliable=False,
            _gallery=gallery,
            _query_embedding=embeddings[0].detach().cpu().numpy(),
            _query_features=features[0],
        )
        photo_b = self.match_query_photo(
            query_path=query_path_b,
            query_side=query_side_b,
            limit=max(limit, 10_000),
            empty_on_no_reliable=False,
            _gallery=gallery,
            _query_embedding=embeddings[1].detach().cpu().numpy(),
            _query_features=features[1],
        )
        combined = self.combine_dual_matches(
            photo_a,
            photo_b,
            abs_threshold=self._settings.match_min_fused_score,
            margin_threshold=self._settings.match_margin_threshold,
            pair_disagree_min_fused_score=self._settings.match_pair_disagree_min_fused_score,
        )
        combined.candidates = self._enrich_paired(combined.candidates)
        combined.photo_a.candidates = combined.photo_a.candidates[:limit]
        combined.photo_b.candidates = combined.photo_b.candidates[:limit]
        combined.candidates = combined.candidates[:limit]
        if not self._settings.match_empty_candidates_on_no_reliable_match:
            return combined
        combined.candidates = public_candidates(
            combined.candidates,
            combined.match_state,
            empty_on_no_reliable=True,
        )
        combined.photo_a = combined.photo_a.model_copy(
            update={
                "candidates": public_candidates(
                    combined.photo_a.candidates,
                    combined.photo_a.match_state,
                    empty_on_no_reliable=True,
                )
            }
        )
        combined.photo_b = combined.photo_b.model_copy(
            update={
                "candidates": public_candidates(
                    combined.photo_b.candidates,
                    combined.photo_b.match_state,
                    empty_on_no_reliable=True,
                )
            }
        )
        return combined

    def compare_indexed_photos(
        self,
        *,
        query_individual_id: UUID,
        query_side: TurtleSide,
        candidate_individual_id: UUID,
        candidate_side: TurtleSide,
    ) -> CompareMatchOut:
        """Direct MiewID / XFeat LighterGlue comparison between two indexed gallery photos."""
        if self._calibrators is None:
            raise CalibratorNotConfiguredError(
                f"Calibrators missing in {self._settings.calibrator_dir}; "
                "run scripts/fit_miewid_calibrators.py"
            )

        query_photo = self._gallery_repo.get_indexed_photo(
            query_individual_id, query_side.value
        )
        candidate_photo = self._gallery_repo.get_indexed_photo(
            candidate_individual_id, candidate_side.value
        )
        if query_photo is None or candidate_photo is None:
            raise PhotoNotFoundError()

        flip = self._settings.match_query_flip
        query_path = self._storage.absolute_path(query_photo.storage_key)
        query_embedding = (
            self._registry.miewid.encode_path(query_path, flip=flip).detach().cpu().numpy()
        )
        global_score = float(candidate_photo.embedding @ query_embedding.astype(np.float64))

        query_features = self._registry.xfeat.extract_features(query_path, flip=flip)
        candidate_path = self._storage.absolute_path(candidate_photo.storage_key)
        candidate_features = self._xfeat_cache.get_or_extract(
            candidate_photo.photo_id, candidate_path, flip=False
        )
        local_match = int(
            self._registry.xfeat.match_count_lighterglue(query_features, candidate_features)
        )

        global_row = np.array([[global_score]], dtype=np.float64)
        local_row = np.array([[float(local_match)]], dtype=np.float64)
        cal_global = calibrate_scores(self._calibrators.md, global_row)
        cal_local = calibrate_scores(self._calibrators.xfeat, local_row)
        fused_score = float(0.5 * (cal_global[0, 0] + cal_local[0, 0]))

        return CompareMatchOut(
            global_score=global_score,
            local_match=local_match,
            fused_score=fused_score,
            global_calibrated=float(cal_global[0, 0]),
            local_calibrated=float(cal_local[0, 0]),
        )

    def overlay_query_candidate(
        self,
        *,
        query_path: Path,
        query_side: TurtleSide,
        candidate_individual_id: UUID,
        candidate_side: TurtleSide,
        max_threads: int = 80,
    ) -> bytes:
        """PNG of query | gallery with XFeat LighterGlue match threads."""
        del query_side
        candidate_photo = self._gallery_repo.get_indexed_photo(
            candidate_individual_id, candidate_side.value
        )
        if candidate_photo is None:
            raise PhotoNotFoundError()

        flip = self._settings.match_query_flip
        query_features = self._registry.xfeat.extract_features(query_path, flip=flip)
        candidate_path = self._storage.absolute_path(candidate_photo.storage_key)
        candidate_features = self._xfeat_cache.get_or_extract(
            candidate_photo.photo_id, candidate_path, flip=False
        )
        pairs = self._registry.xfeat.match_lighterglue(query_features, candidate_features)
        query_preview = self._xfeat_preview(query_path, flip=flip)
        gallery_preview = self._xfeat_preview(candidate_path, flip=False)
        canvas = draw_xfeat_threads(
            query_preview,
            gallery_preview,
            left_xy=pairs.left_xy,
            right_xy=pairs.right_xy,
            scores=pairs.scores,
            max_threads=max_threads,
        )
        return canvas_png_bytes(canvas)

    def overlay_annotations_query_candidate(
        self,
        *,
        query_path: Path,
        query_side: TurtleSide,
        candidate_individual_id: UUID,
        candidate_side: TurtleSide,
        max_threads: int = 80,
    ) -> OverlayAnnotationsOut:
        """Return normalized XFeat/LighterGlue matches for interactive clients."""
        candidate_photo = self._gallery_repo.get_indexed_photo(
            candidate_individual_id, candidate_side.value
        )
        if candidate_photo is None:
            raise PhotoNotFoundError()

        flip = self._settings.match_query_flip
        query_features = self._registry.xfeat.extract_features(query_path, flip=flip)
        candidate_path = self._storage.absolute_path(candidate_photo.storage_key)
        candidate_features = self._xfeat_cache.get_or_extract(
            candidate_photo.photo_id, candidate_path, flip=False
        )
        pairs = self._registry.xfeat.match_lighterglue(query_features, candidate_features)

        # XFeat coordinates are emitted in the resized matcher image. The
        # current pipeline uses a square input, so this is also the dimension
        # used by LighterGlue's image_size tensor.
        feature_size = float(
            self._registry.xfeat.square_size or self._registry.xfeat.max_size or 512
        )
        order = np.argsort(-pairs.scores)[: min(max_threads, len(pairs.scores))]
        annotations: list[OverlayAnnotationOut] = []
        for number, index in enumerate(order, start=1):
            left_x, left_y = pairs.left_xy[index]
            right_x, right_y = pairs.right_xy[index]
            annotations.append(
                OverlayAnnotationOut(
                    feature_id=f"xfeat-{number}",
                    label="xfeat_lighterglue_match",
                    score=float(pairs.scores[index]),
                    query=OverlayPointOut(
                        x=float(np.clip(left_x / feature_size, 0.0, 1.0)),
                        y=float(np.clip(left_y / feature_size, 0.0, 1.0)),
                    ),
                    candidate=OverlayPointOut(
                        x=float(np.clip(right_x / feature_size, 0.0, 1.0)),
                        y=float(np.clip(right_y / feature_size, 0.0, 1.0)),
                    ),
                )
            )
        return OverlayAnnotationsOut(
            side=query_side,
            candidate_individual_id=candidate_individual_id,
            candidate_side=candidate_side,
            annotations=annotations,
        )

    def _xfeat_preview(self, path: Path, *, flip: bool) -> Image.Image:
        xfeat = self._registry.xfeat
        tensor = load_xfeat_image(
            path,
            flip=flip,
            device=xfeat.device,
            max_size=xfeat.max_size,
            square_size=xfeat.square_size,
        )
        arr = (tensor[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255)
        return Image.fromarray(arr.astype(np.uint8))

    def _enrich_candidates(self, candidates: list[MatchCandidateOut]) -> list[MatchCandidateOut]:
        summaries = self._card_summaries([item.individual_id for item in candidates])
        enriched: list[MatchCandidateOut] = []
        for item in candidates:
            extra = summaries.get(item.individual_id)
            if extra is None:
                enriched.append(item)
                continue
            matched = extra.photos.get(item.matched_photo_side)
            enriched.append(
                item.model_copy(
                    update={
                        "profile_code": extra.profile_code,
                        "last_seen_date": extra.last_seen_date,
                        "last_seen_location": extra.last_seen_location,
                        "current_health_status": extra.current_health_status,
                        "photo_url": item.photo_url if matched is None else matched.url,
                    }
                )
            )
        return enriched

    def _enrich_paired(self, candidates: list[PairedCandidateOut]) -> list[PairedCandidateOut]:
        summaries = self._card_summaries([item.individual_id for item in candidates])
        enriched: list[PairedCandidateOut] = []
        for item in candidates:
            extra = summaries.get(item.individual_id)
            if extra is None:
                enriched.append(item)
                continue
            enriched.append(
                item.model_copy(
                    update={
                        "profile_code": extra.profile_code,
                        "name": extra.name,
                        "species": extra.species,
                        "photos": extra.photos,
                        "last_seen_date": extra.last_seen_date,
                        "last_seen_location": extra.last_seen_location,
                        "current_health_status": extra.current_health_status,
                    }
                )
            )
        return enriched

    def _card_summaries(self, individual_ids: list[UUID]) -> dict[UUID, _CardSummary]:
        if not individual_ids:
            return {}
        profiles = self._individual_repo.list_by_ids(individual_ids)
        latest_logs = self._log_repo.latest_for_turtles(individual_ids)
        summaries: dict[UUID, _CardSummary] = {}
        for profile in profiles:
            photos: dict[str, PhotoRefOut | None] = {"left": None, "right": None}
            for photo in profile.photos:
                if photo.meta_deleted_at is not None:
                    continue
                photos[photo.side] = PhotoRefOut(
                    url=f"/api/v1/individuals/{profile.id}/photos/{photo.side}",
                    capture_date=photo.capture_date,
                )
            latest = latest_logs.get(profile.id)
            summaries[profile.id] = _CardSummary(
                profile_code=profile.profile_code,
                name=profile.name,
                species=profile.species,
                current_health_status=HealthStatus(profile.current_health_status),
                last_seen_date=None if latest is None else latest.timestamp,
                last_seen_location=None if latest is None else latest.place_name,
                photos=photos,
            )
        return summaries


@dataclass(frozen=True)
class _CardSummary:
    profile_code: str
    name: str
    species: str
    current_health_status: HealthStatus
    last_seen_date: datetime | None
    last_seen_location: str | None
    photos: dict[str, PhotoRefOut | None]


def _side_ranked(item: MatchCandidateOut) -> SideRankedIdentity:
    return SideRankedIdentity(
        identity=str(item.individual_id),
        rank=item.rank,
        fused_score=item.fused_score,
        global_score=item.global_score,
        confidence=item.confidence,
        above_threshold=item.above_threshold,
    )


def _side_evidence(
    rank: int | None,
    fused_score: float | None,
    source: MatchCandidateOut | None,
) -> SideEvidenceOut:
    return SideEvidenceOut(
        rank=rank,
        fused_score=fused_score,
        confidence=None if source is None else source.confidence,
        confidence_percent=None if source is None else source.confidence_percent,
    )


def _merge_inputs(
    photo_a: MatchResultOut,
    photo_b: MatchResultOut,
) -> tuple[
    list[MatchCandidateOut],
    list[MatchCandidateOut],
    dict[UUID, MatchCandidateOut],
    dict[UUID, MatchCandidateOut],
]:
    """Choose RRF inputs: anatomical L/R when sides differ, else photo_a/photo_b."""
    a_left = photo_a.query.side == TurtleSide.LEFT
    b_left = photo_b.query.side == TurtleSide.LEFT
    if a_left and not b_left:
        left_list, right_list = photo_a.candidates, photo_b.candidates
    elif b_left and not a_left:
        left_list, right_list = photo_b.candidates, photo_a.candidates
    else:
        left_list, right_list = photo_a.candidates, photo_b.candidates
    return (
        left_list,
        right_list,
        {item.individual_id: item for item in left_list},
        {item.individual_id: item for item in right_list},
    )


def _paired_match_state(
    *,
    agreed: bool,
    confidence: float,
    top_a: MatchCandidateOut | None,
    top_b: MatchCandidateOut | None,
    gallery_size: int,
    abs_threshold: float,
    margin_threshold: float,
    pair_disagree_min_fused_score: float,
) -> MatchState:
    return classify_paired_match_state(
        agreed=agreed,
        confidence=confidence,
        gallery_size=gallery_size,
        abs_threshold=abs_threshold,
        margin_threshold=margin_threshold,
        pair_disagree_min_fused_score=pair_disagree_min_fused_score,
        fused_a=0.0 if top_a is None else top_a.fused_score,
        fused_b=0.0 if top_b is None else top_b.fused_score,
        abs_ok_a=bool(top_a is not None and top_a.above_threshold),
        abs_ok_b=bool(top_b is not None and top_b.above_threshold),
        confidence_a=0.0 if top_a is None else top_a.confidence,
        confidence_b=0.0 if top_b is None else top_b.confidence,
        has_a=top_a is not None,
        has_b=top_b is not None,
    )
