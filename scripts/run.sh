#!/usr/bin/env bash
# Run the local backend: Postgres, migrations, then uvicorn.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ML_FLAG_SET=0
ML_ENABLED=true
RELOAD=1
SKIP_DB=0
WITH_UI=0
API_PORT_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: ./scripts/run.sh [options]

Start Postgres (if needed), apply Alembic migrations, and run the FastAPI API.

Options:
  --no-ml       Skip loading MiewID/XFeat (faster boot; match endpoints unavailable)
  --no-reload   Disable uvicorn --reload
  --port PORT   API port (default: API_PORT from .env, or 8000)
  --skip-db     Do not start Postgres; assume it is already up
  --with-ui     Also start the Streamlit test UI
  -h, --help    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-ml) ML_FLAG_SET=1; ML_ENABLED=false; shift ;;
    --no-reload) RELOAD=0; shift ;;
    --skip-db) SKIP_DB=1; shift ;;
    --with-ui) WITH_UI=1; shift ;;
    --port)
      API_PORT_OVERRIDE="${2:-}"
      if [[ -z "${API_PORT_OVERRIDE}" ]]; then
        echo "error: --port requires a value" >&2
        exit 1
      fi
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "error: unknown option $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ! -f .env ]]; then
  echo "No .env found; copying .env.example"
  cp .env.example .env
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

API_PORT="${API_PORT_OVERRIDE:-${API_PORT:-8000}}"
CALIBRATOR_DIR="${CALIBRATOR_DIR:-.data/models/calibrators/miewid}"
if [[ "${ML_FLAG_SET}" -eq 0 ]]; then
  ML_ENABLED="${ML_MODELS_ENABLED:-true}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed (https://docs.astral.sh/uv/)" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  echo "Creating venv and installing dependencies..."
  uv sync --group dev
fi

postgres_healthy() {
  docker compose ps 2>/dev/null | grep -q "healthy"
}

if [[ "${SKIP_DB}" -eq 0 ]]; then
  if postgres_healthy; then
    echo "Postgres already healthy; skipping ./scripts/dev-up.sh"
  else
    "${ROOT}/scripts/dev-up.sh"
  fi
else
  echo "Skipping Postgres (--skip-db)"
fi

echo "Applying migrations..."
uv run alembic upgrade head

mkdir -p .data/media .data/xfeat_cache .data/models

if [[ "${ML_ENABLED}" == "true" ]] && [[ ! -d "${CALIBRATOR_DIR}" || -z "$(ls -A "${CALIBRATOR_DIR}" 2>/dev/null)" ]]; then
  echo "warning: calibrators missing in ${CALIBRATOR_DIR}"
  echo "         /api/v1/match will return 503 until you run:"
  echo "         PYTHONPATH=. uv run python scripts/fit_miewid_calibrators.py"
fi

port_in_use() {
  lsof -i ":${1}" -sTCP:LISTEN >/dev/null 2>&1
}

if port_in_use "${API_PORT}"; then
  echo "Port ${API_PORT} is in use; stopping listeners..."
  pids="$(lsof -ti ":${API_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "${pids}" ]]; then
    # shellcheck disable=SC2086
    kill ${pids} 2>/dev/null || true
    sleep 1
  fi
  if port_in_use "${API_PORT}"; then
    # shellcheck disable=SC2086
    kill -9 ${pids} 2>/dev/null || true
    sleep 1
  fi
fi

UI_PID=""
cleanup() {
  if [[ -n "${UI_PID}" ]] && kill -0 "${UI_PID}" 2>/dev/null; then
    kill "${UI_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${WITH_UI}" -eq 1 ]]; then
  echo "Starting Streamlit test UI on http://localhost:8501 ..."
  uv run streamlit run scripts/test_ui/app.py --server.headless true &
  UI_PID=$!
fi

UVICORN_ARGS=(app.main:app --host 0.0.0.0 --port "${API_PORT}")
if [[ "${RELOAD}" -eq 1 ]]; then
  UVICORN_ARGS+=(--reload)
fi

echo ""
echo "API:     http://localhost:${API_PORT}"
echo "Docs:    http://localhost:${API_PORT}/docs"
echo "Health:  http://localhost:${API_PORT}/health"
if [[ "${WITH_UI}" -eq 1 ]]; then
  echo "Test UI: http://localhost:8501"
fi
echo "ML:      ML_MODELS_ENABLED=${ML_ENABLED}"
echo ""

export ML_MODELS_ENABLED="${ML_ENABLED}"
if [[ "${WITH_UI}" -eq 1 ]]; then
  uv run uvicorn "${UVICORN_ARGS[@]}"
else
  exec uv run uvicorn "${UVICORN_ARGS[@]}"
fi
