#!/usr/bin/env bash
# Single-command launcher for Synvello (separate LLM server + Synvello runtime/UI)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/.venv/bin/python"
LLM_PORT="${SYNVELLO_LLM_PORT:-8765}"
APP_PORT="${SYNVELLO_PORT:-8080}"

NVIDIA_LIBS="$(find "${ROOT_DIR}/.venv/lib" -type d -path "*/site-packages/nvidia/*/lib" 2>/dev/null | paste -sd: -)"
if [[ -n "${NVIDIA_LIBS}" ]]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if [[ ! -d "${ROOT_DIR}/examples/fixtures/fixture_missing_env" ]]; then
  "${PYTHON}" "${ROOT_DIR}/scripts/make_fixtures.py"
fi

echo "Starting separate-process local LLM server on port ${LLM_PORT}..."
"${PYTHON}" "${ROOT_DIR}/scripts/start_llm_server.py" --port "${LLM_PORT}" &
LLM_PID=$!

cleanup() {
  echo "Stopping Synvello services..."
  kill "${LLM_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Waiting for LLM server health on http://127.0.0.1:${LLM_PORT}/v1/models..."
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${LLM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "LLM server ready."
    break
  fi
  sleep 1
done

export SYNVELLO_LLM_BASE_URL="http://127.0.0.1:${LLM_PORT}/v1"
export SYNVELLO_PORT="${APP_PORT}"
echo "Starting Synvello runtime & UI on http://127.0.0.1:${APP_PORT}"
"${PYTHON}" -m synvello.server.app
