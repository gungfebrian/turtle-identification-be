from pathlib import Path
from uuid import UUID

from app.core.config import Settings
from app.core.exceptions import ImageTooLargeError, InvalidImageError
from app.schemas.enums import TurtleSide


class PhotoStorage:
    ALLOWED_CONTENT_TYPES = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }

    def __init__(self, settings: Settings) -> None:
        self._root = Path(settings.media_root)
        self._max_bytes = settings.max_image_bytes

    def validate_upload(self, content_type: str | None, size: int) -> str:
        if content_type not in self.ALLOWED_CONTENT_TYPES:
            raise InvalidImageError("Unsupported image type; use JPEG, PNG, or WebP")
        if size > self._max_bytes:
            raise ImageTooLargeError("Image exceeds maximum size")
        return self.ALLOWED_CONTENT_TYPES[content_type]

    def storage_key(self, turtle_id: UUID, side: TurtleSide, ext: str) -> str:
        return f"individuals/{turtle_id}/{side.value}{ext}"

    def log_storage_key(self, log_id: UUID, photo_id: UUID, ext: str) -> str:
        return f"logs/{log_id}/{photo_id}{ext}"

    def absolute_path(self, storage_key: str) -> Path:
        return self._root / storage_key

    def save(self, storage_key: str, data: bytes) -> None:
        path = self.absolute_path(storage_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete(self, storage_key: str) -> None:
        path = self.absolute_path(storage_key)
        if path.exists():
            path.unlink()

    def read(self, storage_key: str) -> tuple[bytes, str]:
        path = self.absolute_path(storage_key)
        if not path.exists():
            raise FileNotFoundError(storage_key)
        ext = path.suffix.lower()
        content_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(ext, "application/octet-stream")
        return path.read_bytes(), content_type
