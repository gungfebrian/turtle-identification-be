#!/usr/bin/env bash
# Start local dev stack: force Colima, free the Postgres port, then start Postgres.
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
COLIMA_SOCKET="${HOME}/.colima/default/docker.sock"

port_in_use() {
  lsof -i ":${1}" -sTCP:LISTEN >/dev/null 2>&1
}

ensure_docker() {
  if docker info >/dev/null 2>&1; then
    return 0
  fi

  echo "Docker unreachable after freeing port; restarting Colima..."
  colima start
  export DOCKER_HOST="unix://${COLIMA_SOCKET}"

  if ! docker info >/dev/null 2>&1; then
    echo "error: Docker daemon still unreachable at ${DOCKER_HOST}" >&2
    exit 1
  fi
}

stop_docker_on_port() {
  local port="$1"
  local container_ids=""

  while IFS= read -r line; do
    [ -n "${line}" ] || continue
    container_ids="${container_ids} ${line%% *}"
  done < <(docker ps --format '{{.ID}} {{.Ports}}' 2>/dev/null | grep -E "0\.0\.0\.0:${port}->|:::${port}->" || true)

  if [ -n "${container_ids// /}" ]; then
    echo "Stopping Docker containers on port ${port}..."
    # shellcheck disable=SC2086
    docker stop ${container_ids} >/dev/null 2>&1 || true
  fi
}

stop_colima_vm_postgres() {
  if ! command -v colima >/dev/null 2>&1; then
    return 0
  fi
  if ! colima status 2>&1 | grep -q "colima is running"; then
    return 0
  fi

  echo "Stopping Postgres inside Colima VM (if running)..."
  colima ssh -- bash -lc 'pkill -x postgres 2>/dev/null || true' 2>/dev/null || true
}

kill_port_listeners() {
  local port="$1"
  if ! port_in_use "${port}"; then
    return 0
  fi

  echo "Port ${port} is in use; stopping listeners..."
  local pids
  pids="$(lsof -ti ":${port}" -sTCP:LISTEN 2>/dev/null || true)"
  if [ -z "${pids}" ]; then
    echo "error: port ${port} appears in use but no listener PIDs found" >&2
    exit 1
  fi

  # shellcheck disable=SC2086
  kill ${pids} 2>/dev/null || true
  sleep 1

  if port_in_use "${port}"; then
    # shellcheck disable=SC2086
    kill -9 ${pids} 2>/dev/null || true
    sleep 1
  fi
}

free_port() {
  local port="$1"

  stop_docker_on_port "${port}"
  stop_colima_vm_postgres
  kill_port_listeners "${port}"
  ensure_docker

  if port_in_use "${port}"; then
    echo "error: port ${port} still in use after kill attempt" >&2
    lsof -i ":${port}" -sTCP:LISTEN >&2 || true
    exit 1
  fi
}

echo "Stopping any existing Compose Postgres..."
docker-compose down --remove-orphans 2>/dev/null || true

free_port "${POSTGRES_PORT}"

echo "Starting Postgres on port ${POSTGRES_PORT}..."
POSTGRES_PORT="${POSTGRES_PORT}" docker-compose up -d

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
