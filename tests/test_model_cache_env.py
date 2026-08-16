import os
from pathlib import Path

from app.core.config import get_settings


def test_get_settings_exports_resolved_model_cache_dirs(monkeypatch):
    monkeypatch.setenv("HF_HOME", "relative-hf-cache")
    monkeypatch.setenv("TORCH_HOME", "relative-torch-cache")
    monkeypatch.setenv("XDG_CACHE_HOME", "relative-xdg-cache")
    get_settings.cache_clear()

    try:
        get_settings()
        assert Path(os.environ["HF_HOME"]).is_absolute()
        assert Path(os.environ["HF_HOME"]).name == "relative-hf-cache"
        assert Path(os.environ["TORCH_HOME"]).is_absolute()
        assert Path(os.environ["TORCH_HOME"]).name == "relative-torch-cache"
        assert Path(os.environ["XDG_CACHE_HOME"]).is_absolute()
        assert Path(os.environ["XDG_CACHE_HOME"]).name == "relative-xdg-cache"
    finally:
        get_settings.cache_clear()
