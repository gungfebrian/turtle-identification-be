import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:5432/turtle_identification_api"
    )
    # Used by authentication/token signing integrations. Keep this in the runtime
    # environment; the development fallback must never be used in production.
    secret_key: str = Field(
        default="dev-only-change-this-secret-key-before-deploying-32chars",
        min_length=32,
    )
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    ml_device: str = "auto"
    ml_models_enabled: bool = True
    xfeat_top_k: int = 4096
    xfeat_max_size: int | None = None
    xfeat_square_size: int = 512
    xfeat_min_cossim: float = 0.82
    xfeat_lighterglue_top_k: int = 800
    xfeat_lighterglue_batch_size: int = Field(default=4, ge=1)

    media_root: str = ".data/media"
    max_image_bytes: int = 10 * 1024 * 1024
    xfeat_cache_root: str = ".data/xfeat_cache"
    hf_home: str = ".data/models/hf"
    torch_home: str = ".data/models/torch"
    xdg_cache_home: str = ".data/models/cache"
    calibrator_dir: str = ".data/models/calibrators/miewid"

    match_shortlist_fraction: float = 0.4
    match_parallel_workers: int = Field(default=4, ge=1)
    match_query_flip: bool = False
    match_min_fused_score: float = 0.03
    match_margin_threshold: float = 0.7
    match_pair_disagree_min_fused_score: float = 0.05
    match_default_limit: int = 3
    match_empty_candidates_on_no_reliable_match: bool = True
    ml_index_on_upload: bool = True

    miewid_model: str = "conservationxlabs/miewid-msv3"
    miewid_img_size: int = 440
    miewid_calibrator_dir: str = ".data/models/calibrators/miewid"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


def export_model_cache_env(settings: Settings) -> None:
    os.environ["HF_HOME"] = str(Path(settings.hf_home).expanduser().resolve())
    os.environ["TORCH_HOME"] = str(Path(settings.torch_home).expanduser().resolve())
    os.environ["XDG_CACHE_HOME"] = str(Path(settings.xdg_cache_home).expanduser().resolve())


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    export_model_cache_env(settings)
    return settings
