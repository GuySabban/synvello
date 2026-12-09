FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SYNVELLO_HOST=127.0.0.1 \
    SYNVELLO_PORT=8080 \
    SYNVELLO_LLM_PORT=8765 \
    SYNVELLO_BG_LLM_PORT=8766

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    curl \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY synvello ./synvello
COPY frontend ./frontend
COPY scripts ./scripts
COPY docs ./docs

# Install core Apache-2.0 runtime + MIT STT extra.
# Optional GPL-3.0-or-later Piper TTS can be installed explicitly with `.[speech]` (see NOTICE).
RUN python3.10 -m venv /app/.venv \
    && /app/.venv/bin/pip install --upgrade pip \
    && /app/.venv/bin/pip install -e ".[stt]"

EXPOSE 8080 8765 8766

CMD ["/app/scripts/run_synvello.sh"]
