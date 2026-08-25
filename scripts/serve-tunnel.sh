#!/usr/bin/env bash
# Start the local API and expose it through a Cloudflare Quick Tunnel.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

API_PORT="${API_PORT:-8000}"
SERVER_PID=""

usage() {
  cat <<'EOF'
Usage: ./scripts/serve-tunnel.sh [run.sh options]

Start the API with scripts/run.sh, wait until it is healthy, then create a
public Cloudflare Quick Tunnel. Any options are passed to scripts/run.sh.

Examples:
  ./scripts/serve-tunnel.sh
  ./scripts/serve-tunnel.sh --no-ml
  ./scripts/serve-tunnel.sh --port 8080 --skip-db

Requires cloudflared: brew install cloudflared
EOF
}

RUN_ARGS=("$@")
for ((i = 0; i < ${#RUN_ARGS[@]}; i++)); do
  case "${RUN_ARGS[$i]}" in
    -h|--help)
      usage
      exit 0
      ;;
    --port)
      if ((i + 1 >= ${#RUN_ARGS[@]})); then
        echo "error: --port requires a value" >&2
        exit 1
      fi
      API_PORT="${RUN_ARGS[$((i + 1))]}"
      ((i += 1))
      ;;
  esac
done

if ! [[ "${API_PORT}" =~ ^[0-9]+$ ]] || ((API_PORT < 1 || API_PORT > 65535)); then
  echo "error: invalid API port: ${API_PORT}" >&2
  exit 1
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "error: cloudflared is not installed" >&2
  echo "Install it with: brew install cloudflared" >&2
  exit 1
fi

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping API..."
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting API on port ${API_PORT}..."
if ((${#RUN_ARGS[@]} > 0)); then
  "${ROOT}/scripts/run.sh" "${RUN_ARGS[@]}" &
else
  # Bash 3.2 on macOS treats an empty array expansion as unbound with `set -u`.
  "${ROOT}/scripts/run.sh" &
fi
SERVER_PID=$!

echo "Waiting for API health check..."
for _ in $(seq 1 120); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    wait "${SERVER_PID}"
    echo "error: API stopped before becoming healthy" >&2
    exit 1
  fi

  if curl --fail --silent --max-time 2 "http://127.0.0.1:${API_PORT}/health" >/dev/null; then
    echo "API is ready. Starting public tunnel..."
    echo "Press Ctrl-C to stop the tunnel and API."
    echo ""
    cloudflared tunnel --url "http://127.0.0.1:${API_PORT}" 2>&1 | while IFS= read -r line; do
      echo "${line}"
      if [[ "${line}" =~ https://[-a-zA-Z0-9]+\.trycloudflare\.com ]]; then
        echo ""
        echo "PUBLIC API URL: ${BASH_REMATCH[0]}"
        echo "API docs:       ${BASH_REMATCH[0]}/docs"
        echo ""
      fi
    done
    exit "${PIPESTATUS[0]}"
  fi

  sleep 2
done

echo "error: API did not become healthy within 4 minutes" >&2
exit 1
