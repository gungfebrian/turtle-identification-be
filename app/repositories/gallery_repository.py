from dataclasses import dataclass
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.sea_turtle_profile import SeaTurtleProfile
from app.models.turtle_photo import TurtlePhoto


@dataclass(frozen=True)
class GalleryPhoto:
    photo_id: UUID
    turtle_id: UUID
    side: str
    storage_key: str
    embedding: np.ndarray


class GalleryRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list_indexed_photos(self) -> list[GalleryPhoto]:
        stmt = (
            select(TurtlePhoto)
            .join(SeaTurtleProfile, TurtlePhoto.turtle_id == SeaTurtleProfile.id)
            .where(
                SeaTurtleProfile.meta_deleted_at.is_(None),
                TurtlePhoto.meta_deleted_at.is_(None),
                TurtlePhoto.embedding.is_not(None),
            )
        )
        photos = self.db.scalars(stmt).all()
        items: list[GalleryPhoto] = []
        for photo in photos:
            embedding = np.asarray(photo.embedding, dtype=np.float64)
            items.append(
                GalleryPhoto(
                    photo_id=photo.id,
                    turtle_id=photo.turtle_id,
                    side=photo.side,
                    storage_key=photo.storage_key,
                    embedding=embedding,
                )
            )
        return items

    def get_photo(self, photo_id: UUID) -> TurtlePhoto | None:
        return self.db.get(TurtlePhoto, photo_id)
