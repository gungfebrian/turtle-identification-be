from functools import lru_cache
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:5432/turtle_identification_api"
    )
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    ml_device: str = "auto"
    ml_models_enabled: bool = True
    mega_descriptor_model: str = "hf-hub:BVRA/MegaDescriptor-L-384"
    mega_descriptor_img_size: int = 384
    xfeat_top_k: int = 4096
    xfeat_max_size: int | None = None
    xfeat_square_size: int = 512
    xfeat_min_cossim: float = 0.82

    media_root: str = ".data/media"
    max_image_bytes: int = 10 * 1024 * 1024

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
