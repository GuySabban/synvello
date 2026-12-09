#!/usr/bin/env bash
# Single-command launcher for Synvello (isolated foreground + background LLM servers + Synvello runtime/UI)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/.venv/bin/python"
FG_LLM_PORT="${SYNVELLO_LLM_PORT:-8765}"
BG_LLM_PORT="${SYNVELLO_BG_LLM_PORT:-8766}"
APP_PORT="${SYNVELLO_PORT:-8080}"
APP_HOST="${SYNVELLO_HOST:-127.0.0.1}"

if [[ "${FG_LLM_PORT}" == "${BG_LLM_PORT}" ]]; then
  echo "ERROR: SYNVELLO_LLM_PORT (${FG_LLM_PORT}) and SYNVELLO_BG_LLM_PORT (${BG_LLM_PORT}) must differ to avoid single-slot foreground starvation." >&2
  exit 1
fi

NVIDIA_LIBS="$(find "${ROOT_DIR}/.venv/lib" -type d -path "*/site-packages/nvidia/*/lib" 2>/dev/null | paste -sd: -)"
if [[ -n "${NVIDIA_LIBS}" ]]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if [[ ! -d "${ROOT_DIR}/examples/fixtures/fixture_missing_env" ]]; then
  "${PYTHON}" "${ROOT_DIR}/scripts/make_fixtures.py"
fi

echo "Starting isolated foreground LLM server on port ${FG_LLM_PORT}..."
"${PYTHON}" "${ROOT_DIR}/scripts/start_llm_server.py" --port "${FG_LLM_PORT}" &
FG_LLM_PID=$!

echo "Starting isolated background LLM server on port ${BG_LLM_PORT}..."
"${PYTHON}" "${ROOT_DIR}/scripts/start_llm_server.py" --port "${BG_LLM_PORT}" &
BG_LLM_PID=$!

cleanup() {
  echo "Stopping Synvello services..."
  kill "${FG_LLM_PID}" "${BG_LLM_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for_llm() {
  local label="$1"
  local port="$2"
  echo "Waiting for ${label} LLM server health on http://127.0.0.1:${port}/v1/models..."
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "${label} LLM server ready on port ${port}."
      return 0
    fi
    sleep 1
  done
  echo "ERROR: ${label} LLM server on port ${port} failed to become ready." >&2
  return 1
}

wait_for_llm "Foreground" "${FG_LLM_PORT}"
wait_for_llm "Background" "${BG_LLM_PORT}"

export SYNVELLO_LLM_BASE_URL="http://127.0.0.1:${FG_LLM_PORT}/v1"
export SYNVELLO_BG_LLM_BASE_URL="http://127.0.0.1:${BG_LLM_PORT}/v1"
export SYNVELLO_HOST="${APP_HOST}"
export SYNVELLO_PORT="${APP_PORT}"
echo "Starting Synvello runtime & UI on http://${APP_HOST}:${APP_PORT}"
"${PYTHON}" -m synvello.server.app
