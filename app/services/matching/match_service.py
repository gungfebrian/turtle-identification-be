"""A CalShortlist identification: MiewID shortlist → XFeat LighterGlue → calibrated fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import CalibratorNotConfiguredError, EmptyGalleryError, PhotoNotFoundError
from app.core.ml_state import ModelRegistry
from app.repositories.gallery_repository import GalleryPhoto, GalleryRepository
from app.schemas.enums import TurtleSide
from app.schemas.match import (
    CompareMatchOut,
    DualMatchResultOut,
    MatchCandidateOut,
    MatchQueryOut,
    MatchResultOut,
)
from app.services.matching.fusion import (
    calibrated_shortlist_fusion_row,
    dual_query_prediction,
    rival_margin_share,
    shortlist_order,
)
from app.services.ml.calibration import CalibratorBundle, calibrate_scores
from app.services.ml.xfeat_cache import XFeatCache
from app.services.ml.xfeat_matcher import load_xfeat_image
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
        self._storage = PhotoStorage(settings)
        self._xfeat_cache = XFeatCache(Path(settings.xfeat_cache_root), registry.xfeat)
        self._calibrators = CalibratorBundle.load(Path(settings.calibrator_dir))

    def match_query_photo(
        self,
        *,
        query_path: Path,
        query_side: TurtleSide,
        limit: int,
    ) -> MatchResultOut:
        if self._calibrators is None:
            raise CalibratorNotConfiguredError(
                f"Calibrators missing in {self._settings.calibrator_dir}; "
                "run scripts/fit_miewid_calibrators.py"
            )

        gallery = self._gallery_repo.list_indexed_photos()
        if not gallery:
            raise EmptyGalleryError()

        gallery = self.filter_same_side_gallery(gallery, query_side)
        if not gallery:
            raise EmptyGalleryError()

        flip = self._settings.match_query_flip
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

        query_features = self._registry.xfeat.extract_features(query_path, flip=flip)
        short_indices, _ = shortlist_order(global_row[0], shortlist_n)
        for idx in short_indices:
            photo = gallery[int(idx)]
            image_path = self._storage.absolute_path(photo.storage_key)
            db_features = self._xfeat_cache.get_or_extract(photo.photo_id, image_path, flip=False)
            local_row[0, int(idx)] = float(
                self._registry.xfeat.match_count_lighterglue(query_features, db_features)
            )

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
        for rank, (item, confidence) in enumerate(zip(ranked[:limit], shares[:limit], strict=True), start=1):
            candidates.append(
                MatchCandidateOut(
                    individual_id=item.photo.turtle_id,
                    name=item.photo.name,
                    species=item.photo.species,
                    rank=rank,
                    fused_score=item.fused_score,
                    confidence=float(confidence),
                    global_score=item.global_score,
                    global_calibrated=item.global_calibrated,
                    local_match=int(item.local_match),
                    local_calibrated=item.local_calibrated,
                    matched_photo_id=item.photo.photo_id,
                    matched_photo_side=item.photo.side,
                    above_threshold=item.fused_score >= threshold,
                )
            )

        return MatchResultOut(
            method=self.METHOD,
            query=MatchQueryOut(side=query_side, flipped=flip),
            candidates=candidates,
            gallery_size=n_gallery,
            shortlist_size=shortlist_n,
        )

    @staticmethod
    def combine_dual_matches(photo_a: MatchResultOut, photo_b: MatchResultOut) -> DualMatchResultOut:
        top_a = photo_a.candidates[0] if photo_a.candidates else None
        top_b = photo_b.candidates[0] if photo_b.candidates else None
        picked, agreed, confidence = dual_query_prediction(
            None if top_a is None else top_a.individual_id,
            0.0 if top_a is None else top_a.confidence,
            None if top_b is None else top_b.individual_id,
            0.0 if top_b is None else top_b.confidence,
        )
        if picked is None:
            return DualMatchResultOut(
                photo_a=photo_a,
                photo_b=photo_b,
                agreed=False,
                confidence=0.0,
            )
        winner = top_a if top_a is not None and top_a.individual_id == picked else top_b
        return DualMatchResultOut(
            photo_a=photo_a,
            photo_b=photo_b,
            agreed=agreed,
            individual_id=picked,
            name=None if winner is None else winner.name,
            species=None if winner is None else winner.species,
            confidence=confidence,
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
        inner_limit = max(limit, 5)
        photo_a = self.match_query_photo(
            query_path=query_path_a,
            query_side=query_side_a,
            limit=inner_limit,
        )
        photo_b = self.match_query_photo(
            query_path=query_path_b,
            query_side=query_side_b,
            limit=inner_limit,
        )
        return self.combine_dual_matches(photo_a, photo_b)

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
