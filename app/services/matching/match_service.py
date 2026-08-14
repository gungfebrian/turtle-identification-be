"""A CalShortlist identification: MD shortlist → XFeat → calibrated fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import CalibratorNotConfiguredError, EmptyGalleryError
from app.core.ml_state import ModelRegistry
from app.repositories.gallery_repository import GalleryPhoto, GalleryRepository
from app.schemas.enums import TurtleSide
from app.schemas.match import MatchCandidateOut, MatchQueryOut, MatchResultOut
from app.services.matching.fusion import calibrated_shortlist_fusion_row, shortlist_order
from app.services.ml.calibration import CalibratorBundle, calibrate_scores
from app.services.ml.xfeat_cache import XFeatCache
from app.services.ml.xfeat_matcher import XFeatImageFeatures
from app.services.photo_storage import PhotoStorage


@dataclass(frozen=True)
class _ScoredPhoto:
    gallery_index: int
    photo: GalleryPhoto
    md_score: float
    xfeat_count: float
    md_calibrated: float
    xfeat_calibrated: float
    fused_score: float


class MatchService:
    METHOD = "cal_shortlist"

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
                "run scripts/fit_default_calibrators.py"
            )

        gallery = self._gallery_repo.list_indexed_photos()
        if not gallery:
            raise EmptyGalleryError()

        flip = self._settings.match_query_flip
        query_embedding = (
            self._registry.mega_descriptor.encode_path(query_path, flip=flip).detach().cpu().numpy()
        )

        gallery_matrix = np.stack([photo.embedding for photo in gallery], axis=0)
        md_scores = gallery_matrix @ query_embedding.astype(np.float64)

        n_gallery = len(gallery)
        shortlist_n = max(1, round(self._settings.match_shortlist_fraction * n_gallery))
        shortlist_n = min(shortlist_n, n_gallery)

        md_row = md_scores.reshape(1, -1)
        xfeat_row = np.full((1, n_gallery), -np.inf, dtype=np.float64)

        query_features = self._registry.xfeat.extract_features(query_path, flip=flip)
        short_indices, _ = shortlist_order(md_row[0], shortlist_n)
        for idx in short_indices:
            photo = gallery[int(idx)]
            image_path = self._storage.absolute_path(photo.storage_key)
            db_features = self._xfeat_cache.get_or_extract(photo.photo_id, image_path, flip=False)
            xfeat_row[0, int(idx)] = float(
                self._registry.xfeat.match_count(query_features, db_features)
            )

        cal_md = calibrate_scores(self._calibrators.md, md_row)
        cal_xfeat = calibrate_scores(self._calibrators.xfeat, xfeat_row)

        rank_scores, short, fused_short, _rest = calibrated_shortlist_fusion_row(
            md_row[0],
            cal_md[0],
            cal_xfeat[0],
            shortlist_n,
        )

        scored: list[_ScoredPhoto] = []
        for local_i, gallery_idx in enumerate(short):
            idx = int(gallery_idx)
            scored.append(
                _ScoredPhoto(
                    gallery_index=idx,
                    photo=gallery[idx],
                    md_score=float(md_row[0, idx]),
                    xfeat_count=float(xfeat_row[0, idx]),
                    md_calibrated=float(cal_md[0, idx]),
                    xfeat_calibrated=float(cal_xfeat[0, idx]),
                    fused_score=float(fused_short[local_i]),
                )
            )

        by_individual: dict[UUID, _ScoredPhoto] = {}
        for item in scored:
            existing = by_individual.get(item.photo.turtle_id)
            if existing is None or item.fused_score > existing.fused_score:
                by_individual[item.photo.turtle_id] = item

        ranked = sorted(by_individual.values(), key=lambda x: (-x.fused_score, -x.md_score))
        threshold = self._settings.match_min_fused_score
        candidates: list[MatchCandidateOut] = []
        for rank, item in enumerate(ranked[:limit], start=1):
            candidates.append(
                MatchCandidateOut(
                    individual_id=item.photo.turtle_id,
                    rank=rank,
                    fused_score=item.fused_score,
                    md_score=item.md_score,
                    md_calibrated=item.md_calibrated,
                    xfeat_match_count=int(item.xfeat_count),
                    xfeat_calibrated=item.xfeat_calibrated,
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
