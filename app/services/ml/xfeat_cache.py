"""Disk cache for XFeat features keyed by photo id."""

from __future__ import annotations

import pickle
from pathlib import Path
from uuid import UUID

from app.services.ml.xfeat_matcher import XFeatImageFeatures, XFeatMatcher


class XFeatCache:
    def __init__(self, root: Path, matcher: XFeatMatcher) -> None:
        self._root = root
        self._matcher = matcher
        self._root.mkdir(parents=True, exist_ok=True)

    def cache_path(self, photo_id: UUID) -> Path:
        tag = self._matcher.resize_tag
        return self._root / f"{photo_id}_{tag}.pkl"

    def load(self, photo_id: UUID) -> XFeatImageFeatures | None:
        path = self.cache_path(photo_id)
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        return XFeatImageFeatures.from_cpu_dict(payload)

    def save(self, photo_id: UUID, features: XFeatImageFeatures) -> None:
        path = self.cache_path(photo_id)
        with path.open("wb") as fh:
            pickle.dump(features.to_cpu_dict(), fh)

    def extract_and_cache(self, photo_id: UUID, image_path: Path, *, flip: bool = False) -> XFeatImageFeatures:
        features = self._matcher.extract_features(image_path, flip=flip)
        self.save(photo_id, features)
        return features

    def get_or_extract(
        self, photo_id: UUID, image_path: Path, *, flip: bool = False
    ) -> XFeatImageFeatures:
        cached = self.load(photo_id)
        if cached is not None:
            return cached
        return self.extract_and_cache(photo_id, image_path, flip=flip)

    def delete(self, photo_id: UUID) -> None:
        path = self.cache_path(photo_id)
        if path.is_file():
            path.unlink()
