"""Compute and persist MegaDescriptor embeddings for gallery photos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from app.core.ml_state import ModelRegistry
from app.models.turtle_photo import TurtlePhoto
from app.services.ml.xfeat_cache import XFeatCache

EMBEDDING_DIM = 1536


class EmbeddingIndexer:
    def __init__(self, registry: ModelRegistry, xfeat_cache: XFeatCache) -> None:
        self._md = registry.mega_descriptor
        self._xfeat_cache = xfeat_cache

    def index_photo(self, db: Session, photo: TurtlePhoto, image_path: Path) -> None:
        embedding = self._md.encode_path(image_path, flip=False)
        photo.embedding = np.asarray(embedding.detach().cpu(), dtype=np.float32)
        self._xfeat_cache.extract_and_cache(photo.id, image_path, flip=False)
        db.commit()
        db.refresh(photo)

    def reindex_photo(self, db: Session, photo: TurtlePhoto, image_path: Path) -> None:
        self._xfeat_cache.delete(photo.id)
        self.index_photo(db, photo, image_path)
