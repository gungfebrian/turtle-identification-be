# Turtle Identification API

FastAPI backend for turtle identification. The API runs locally; only Postgres runs in Docker Compose.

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
| pytest | 9.1.1 |
| Docker image | pgvector/pgvector:0.8.6-pg17 |

## Local development

1. Copy environment variables:

```bash
cp .env.example .env
```

2. Install dependencies:

```bash
uv sync --group dev
```

3. Start Postgres (force-switches Docker to Colima first):

```bash
./scripts/dev-up.sh
```

If you only need to point your shell at Colima:

```bash
source scripts/switch-docker.sh
docker-compose up -d
```

4. Run migrations:

```bash
uv run alembic upgrade head
```

5. Start the API:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

6. Verify:

```bash
curl http://localhost:8000/health
open http://localhost:8000/docs
uv run pytest
```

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
