# syntax=docker/dockerfile:1
# poselib (scm-xfeat) has no linux/arm64 wheel — build linux/amd64.

FROM --platform=linux/amd64 python:3.12-slim-bookworm AS runtime

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    HF_HOME=/data/models/hf \
    TORCH_HOME=/data/models/torch \
    XDG_CACHE_HOME=/data/models/cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MEDIA_ROOT=/data/media \
    XFEAT_CACHE_ROOT=/data/xfeat_cache \
    CALIBRATOR_DIR=/data/models/calibrators/miewid \
    MIEWID_CALIBRATOR_DIR=/data/models/calibrators/miewid \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY alembic.ini docker-entrypoint.sh ./
COPY app ./app
COPY alembic ./alembic

RUN chmod +x /app/docker-entrypoint.sh \
    && mkdir -p /data/media /data/xfeat_cache /data/models/hf /data/models/torch /data/models/cache /data/models/calibrators/miewid \
    && useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app /data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

ENTRYPOINT ["/app/docker-entrypoint.sh"]
