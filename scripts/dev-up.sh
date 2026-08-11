#!/usr/bin/env bash
# Start local dev stack: force Colima, then Postgres (with port fallback).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=scripts/switch-docker.sh
source "${ROOT}/scripts/switch-docker.sh"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

POSTGRES_PORT="${POSTGRES_PORT:-5432}"

port_in_use() {
  lsof -i ":${1}" -sTCP:LISTEN >/dev/null 2>&1
}

start_postgres() {
  local port="$1"
  POSTGRES_PORT="${port}" docker-compose up -d
}

echo "Starting Postgres on port ${POSTGRES_PORT}..."
if start_postgres "${POSTGRES_PORT}" 2>/tmp/turtle-dev-up.log; then
  :
elif grep -q "port is already allocated" /tmp/turtle-dev-up.log && [ "${POSTGRES_PORT}" = "5432" ]; then
  echo "Port 5432 is in use; retrying on 5433..."
  POSTGRES_PORT=5433
  start_postgres "${POSTGRES_PORT}"
  echo ""
  echo "Update your .env:"
  echo "  POSTGRES_PORT=5433"
  echo "  DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/turtle_identification_api"
else
  cat /tmp/turtle-dev-up.log >&2
  exit 1
fi

echo "Waiting for Postgres to become healthy..."
for _ in $(seq 1 30); do
  if docker-compose ps 2>/dev/null | grep -q "healthy"; then
    break
  fi
  sleep 2
done

docker-compose ps
echo ""
echo "Postgres ready on localhost:${POSTGRES_PORT}"
echo "Run migrations: uv run alembic upgrade head"
