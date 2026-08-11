#!/usr/bin/env bash
# Force-switch Docker CLI to Colima and ensure the daemon is running.
set -euo pipefail

COLIMA_SOCKET="${HOME}/.colima/default/docker.sock"

if ! command -v colima >/dev/null 2>&1; then
  echo "error: colima not installed (brew install colima docker docker-compose)" >&2
  exit 1
fi

if ! colima status 2>&1 | grep -q "colima is running"; then
  echo "Starting Colima..."
  colima start
fi

export DOCKER_HOST="unix://${COLIMA_SOCKET}"

if docker context ls --format '{{.Name}}' 2>/dev/null | grep -qx colima; then
  docker context use colima >/dev/null 2>&1 || true
fi

if ! docker info >/dev/null 2>&1; then
  echo "error: Docker daemon not reachable at ${DOCKER_HOST}" >&2
  exit 1
fi

echo "Docker force-switched to Colima."
echo "  DOCKER_HOST=${DOCKER_HOST}"

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo ""
  echo "This export applies only to subprocesses of this script."
  echo "For your current shell, run:"
  echo "  source scripts/switch-docker.sh"
fi
