# ML pipeline guide

This backend uses two complementary computer-vision stages for turtle
identification:

1. **MiewID-msv3** produces a global embedding for fast gallery shortlisting.
2. **XFeat with LighterGlue** verifies local visual agreement between the query
   and shortlisted gallery photos.

The matching service fuses those signals and returns an evidence state such as
`likely_match`, `review`, or `no_reliable_match`. A low-confidence result is
not treated as proof that a turtle is absent from the gallery.

## Startup lifecycle

The ML lifecycle is intentionally explicit:

1. `Settings` reads model and cache configuration from `.env`.
2. `export_model_cache_env()` maps the configured cache directories to the
   Hugging Face, Torch, and XDG cache environment variables.
3. When `ML_MODELS_ENABLED=true`, the application loads MiewID and XFeat into
   a shared `ModelRegistry` during startup.
4. `GET /api/v1/models/status` runs a readiness smoke check against both
   components before the client enables upload/match flows.

The loader is in `app/services/ml/loader.py`; the registry boundary is in
`app/core/ml_state.py`; readiness checks are in
`app/services/ml/diagnostics.py`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ML_MODELS_ENABLED` | `true` | Load the neural models during startup. |
| `ML_DEVICE` | `auto` | Select CPU, CUDA, or the platform default. |
| `MIEWID_MODEL` | `conservationxlabs/miewid-msv3` | Hugging Face model identifier. |
| `HF_HOME` | `.data/models/hf` | Hugging Face model cache. |
| `TORCH_HOME` | `.data/models/torch` | Torch cache. |
| `XDG_CACHE_HOME` | `.data/models/cache` | Shared application cache. |
| `CALIBRATOR_DIR` | `.data/models/calibrators/miewid` | Fitted MiewID score calibrators. |
| `XFEAT_CACHE_ROOT` | `.data/xfeat_cache` | Per-photo XFeat keypoint cache. |
| `ML_INDEX_ON_UPLOAD` | `true` | Index new photos when they are uploaded. |

Keep model files, media, and calibration outputs under `.data/`; they are
runtime artifacts and should not be committed to Git.

## Local workflows

### Fast API iteration without model downloads

Use this mode for CRUD, migration, and API work that does not exercise image
matching:

```bash
ML_MODELS_ENABLED=false uv run uvicorn app.main:app --reload --port 8000
```

The process health endpoint remains available, while the model readiness
endpoint correctly reports `503` because the registry is disabled.

### Full matching development

```bash
cp .env.example .env
uv sync --group dev
./scripts/dev-up.sh
uv run alembic upgrade head
./scripts/run.sh
```

The first ML-enabled start may download MiewID weights. To warm the cache
before starting the API:

```bash
HF_HOME=.data/models/hf \
TORCH_HOME=.data/models/torch \
uv run python -c "from transformers import AutoModel; from scm_xfeat import XFeat; AutoModel.from_pretrained('conservationxlabs/miewid-msv3', trust_remote_code=True); XFeat(); print('Models cached.')"
```

Verify process liveness separately from model readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/models/status
```

## Match data flow

```text
uploaded photo(s)
       |
       v
MiewID embedding + calibrated shortlist
       |
       v
XFeat keypoints + LighterGlue local verification
       |
       v
score fusion and evidence gates
       |
       v
likely_match | review | no_reliable_match
```

The absolute thresholds and margin rules are documented in
`docs/matching-findings.md`. When `no_reliable_match` is returned, the default
API behavior may intentionally return an empty `candidates` list; this means
the evidence is weak, not that the gallery is empty.

## Diagnostics and failure handling

- `/health` answers whether the API process is alive.
- `/api/v1/models/status` answers whether MiewID and XFeat are loaded and can
  execute a smoke test.
- A `503` from the model status endpoint means the client should keep image
  matching disabled and surface a retry state.
- If startup fails while loading weights, inspect the configured cache paths,
  device selection, and model download permissions before changing matching
  thresholds.
- If a model is unavailable during CRUD-only development, use
  `ML_MODELS_ENABLED=false` rather than silently replacing inference with a
  different model.

## Verification

Run the focused ML and matching tests while iterating, then run the complete
suite before publishing:

```bash
uv run pytest tests/test_ml_loader.py tests/test_model_diagnostics.py tests/test_match_service.py
uv run pytest
```

Changes to model loading, cache paths, or score fusion should include a
regression test and an update to the relevant API or findings documentation.
