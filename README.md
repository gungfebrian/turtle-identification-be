# Turtle Identification API

FastAPI backend for turtle identification. The API runs locally; only Postgres runs in Docker Compose.

## How to run

### First-time setup

```bash
cp .env.example .env
uv sync --group dev
./scripts/dev-up.sh
uv run alembic upgrade head
```

Optional — pre-download ML weights before the first API start (avoids a long cold boot):

```bash
uv run python -c "
import timm
from scm_xfeat import XFeat
timm.create_model('hf-hub:BVRA/MegaDescriptor-L-384', num_classes=0, pretrained=True)
XFeat()
print('Models cached.')
"
```

### Start the API

```bash
uv run uvicorn app.main:app --reload --port 8000
```

On startup the API loads **MegaDescriptor** and **XFeat** when `ML_MODELS_ENABLED=true` (default). The first run downloads MegaDescriptor from HuggingFace; later starts use the cache. Expect a slower first boot.

To skip model loading during local dev:

```bash
ML_MODELS_ENABLED=false uv run uvicorn app.main:app --reload --port 8000
```

### Verify

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/models/status
open http://localhost:8000/docs
uv run pytest
```

### Daily workflow

After the first setup, you only need:

```bash
./scripts/dev-up.sh          # Postgres (skip if already running)
uv run uvicorn app.main:app --reload --port 8000
```

Stop Postgres:

```bash
docker compose down
```

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Docker (for Postgres)

## Pinned stack (2026-08-11)

| Component | Version |
| --- | --- |
| fastapi | 0.141.1 |
| uvicorn | 0.52.1 |
| pydantic-settings | 2.15.0 |
| SQLAlchemy | 2.0.51 |
| psycopg | 3.3.4 |
| alembic | 1.19.1 |
| scm-xfeat | 0.1.4 |
| timm | 1.0.28 |
| torchvision | 0.28.0 |
| pillow | 12.3.0 |
| pytest | 9.1.1 |
| Docker image | pgvector/pgvector:0.8.6-pg17 |

## Local development notes

`./scripts/dev-up.sh` force-switches Docker to Colima, kills anything listening on `POSTGRES_PORT` (default 5432), restarts Colima if Docker breaks, then starts the Compose Postgres container on that port.

Manual Docker (without the script):

```bash
source scripts/switch-docker.sh
docker compose up -d
```

### ML model settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `ML_MODELS_ENABLED` | `true` | Set `false` to skip model load (faster dev/tests) |
| `ML_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |

## Project layout

```
app/
├── main.py              # FastAPI app, CORS, router registration
├── core/                # config, exceptions
├── api/                 # deps, v1 routers
├── db/                  # SQLAlchemy engine/session
├── models/              # ORM models (empty for now)
├── schemas/             # Pydantic request/response models
├── services/            # business logic (empty for now)
└── repositories/        # DB access (empty for now)
```

## API docs

- OpenAPI: http://localhost:8000/docs
- FE integration notes: [`docs/api/`](docs/api/)
