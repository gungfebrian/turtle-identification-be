# Turtle Identification API

FastAPI backend for turtle identification. Locally, the API runs with uvicorn and only Postgres runs in Docker Compose. The API image can also be built and published to GHCR.

## How to run

### First-time setup

```bash
cp .env.example .env
uv sync --group dev
./scripts/dev-up.sh
uv run alembic upgrade head
```

Optional — pre-download ML weights into `.data/models` (avoids a long cold boot):

```bash
HF_HOME=.data/models/hf TORCH_HOME=.data/models/torch uv run python -c "
from transformers import AutoModel
from scm_xfeat import XFeat
AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True)
XFeat()
print('Models cached.')
"
```

### Start the API

One command (Postgres if needed, migrations, then uvicorn):

```bash
./scripts/run.sh
```

`./scripts/run.sh --help` lists flags (`--no-ml`, `--skip-db`, `--with-ui`, `--port`).

To start the API and expose it through a temporary public Cloudflare URL:

```bash
brew install cloudflared # first time only
./scripts/serve-tunnel.sh
```

The script accepts the same options as `run.sh`, for example
`./scripts/serve-tunnel.sh --no-ml --port 8080`. Press Ctrl-C to stop both the
tunnel and API. Quick Tunnel URLs are temporary and change on each run.

Or start uvicorn yourself after Postgres is up:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

On startup the API loads **MiewID-msv3** and **XFeat** (with LighterGlue) when `ML_MODELS_ENABLED=true` (default). The first run downloads MiewID from HuggingFace; later starts use the cache. Expect a slower first boot.

To skip model loading during local dev:

```bash
ML_MODELS_ENABLED=false uv run uvicorn app.main:app --reload --port 8000
```

For the model lifecycle, cache layout, diagnostics, and matching data flow,
see the [ML pipeline guide](docs/ml-pipeline.md).

### Verify

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/models/status
open http://localhost:8000/docs
uv run pytest
```

### Test UI (Streamlit)

With the API running (`ML_MODELS_ENABLED=true` for match + photo indexing):

```bash
uv sync --group dev
uv run streamlit run scripts/test_ui/app.py
```

Opens a browser UI to create individuals, upload left/right photos, browse the gallery, and run CalShortlist match queries against `http://localhost:8000`.

### Daily workflow

After the first setup, you only need:

```bash
./scripts/run.sh
```

Postgres-only (no API):

```bash
./scripts/dev-up.sh
```

Stop Postgres:

```bash
docker compose down
```

## Docker (API + Postgres)

The published image is **backend only** (`linux/amd64`). MiewID weights live on the host under `.data/models` and survive image updates.

### Pull the image

Image: [`ghcr.io/abui-am/turtle-identification-be`](https://github.com/abui-am/turtle-identification-be/pkgs/container/turtle-identification-be)

```bash
# GHCR packages start private even when the git repo is public — log in first
echo "$GITHUB_TOKEN" | docker login ghcr.io -u YOUR_GITHUB_USERNAME --password-stdin

docker pull ghcr.io/abui-am/turtle-identification-be:latest
```

`GITHUB_TOKEN` needs `read:packages` (a classic PAT, or `gh auth token` after `gh auth login`).

If pull prints **`denied`**: you are not logged in, **or the image has not been published yet**. GHCR returns `denied` (not `not found`) to anonymous clients. After the first `docker push`, open [package settings](https://github.com/users/abui-am/packages/container/turtle-identification-be/settings) and set visibility to **Public** if anonymous pulls should work.

Tags:

| Tag | When |
| --- | --- |
| `latest` | Manual workflow dispatch, or the latest `v*` git tag |
| `0.1.0` (no `v` prefix) | Git tag `v0.1.0` |

On Apple Silicon, pull still works; Docker runs the amd64 image via emulation.

### Run the pulled image

From this repo (needs `docker-compose.yml` + `.env`):

```bash
cp .env.example .env
mkdir -p .data/models .data/media .data/xfeat_cache
docker compose --profile app pull
docker compose --profile app up -d
```

Do **not** pass `--build` if you want the GHCR image. `--build` compiles from local source instead.

Postgres-only Compose is unchanged (`docker compose up -d` without `--profile app`).

### Model cache (not in the image)

| Host path | Container path | Contents |
| --- | --- | --- |
| `.data/models` | `/data/models` | MiewID Hugging Face cache, torch cache, calibrators |
| `.data/media` | `/data/media` | Uploaded photos |
| `.data/xfeat_cache` | `/data/xfeat_cache` | Per-photo XFeat keypoints (not the neural net) |

XFeat / LighterGlue weights ship inside the `scm-xfeat` package. MiewID is downloaded once into `.data/models/hf`. `docker compose pull` / recreate does **not** re-download it. `docker compose down -v` only removes the Postgres volume; model files stay on disk.

Pre-download without starting the API:

```bash
huggingface-cli download conservationxlabs/miewid-msv3 --cache-dir .data/models/hf
```

Mount fitted calibrators at `.data/models/calibrators/miewid` before calling `/api/v1/match`.

### Publish (GitHub Actions)

Do **not** build `linux/amd64` on an Apple Silicon Mac — that runs under QEMU and is extremely slow. Publish from GitHub Actions (`ubuntu-latest`, native amd64):

1. Push this repo (the workflow file must be on GitHub).
2. GitHub → **Actions** → **Publish Docker image** → **Run workflow**.
3. After the first successful run, set the package to **Public** in [package settings](https://github.com/users/abui-am/packages/container/turtle-identification-be/settings) if anonymous `docker pull` should work.

Git tags `v*` also publish (`v0.1.0` → `:0.1.0` and `:latest`).

Local Compose rebuild (only if you need to test the Dockerfile here):

```bash
docker compose --profile app up --build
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
| torchvision | 0.28.0 |
| pillow | 12.3.0 |
| pytest | 9.1.1 |
| Postgres image | pgvector/pgvector:0.8.6-pg17 |
| API image | `ghcr.io/abui-am/turtle-identification-be` |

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
| `HF_HOME` | `.data/models/hf` | Hugging Face cache (MiewID). Survives Docker image updates. |
| `TORCH_HOME` | `.data/models/torch` | Torch hub cache |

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

## Matching eval

Same-side benchmarks (MiewID + XFeat LighterGlue
CalShortlist, and why pair match uses rank-1 fallback not unique top-5):
[`docs/matching-findings.md`](docs/matching-findings.md).

## API docs

- OpenAPI: http://localhost:8000/docs
- FE integration notes: [`docs/api/`](docs/api/)
- iOS app wiring: [`docs/ios-integration.md`](docs/ios-integration.md)
