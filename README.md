# Synvello — Intelligence without turns

Open-source real-time conversational interface for agentic AI.

> **Current implementation**: Validated **cascaded approximation** (`native_full_duplex_speech=False`, `simulated_cascaded_duplex=True`) using `faster-whisper` (CUDA FP16, buffered utterance mode), Apache-2.0 `Qwen2.5-7B-Instruct-Q4_K_M` (separate foreground/background `llama-cpp-python` processes), and `piper-tts`, behind a model-independent `InteractionEngine` interface ready for future native full-duplex models (MoshiRAG / PersonaPlex).

## Highlights

- **Continuous conversation during background agent execution**: Foreground conversation and background tool execution run on independent LLM clients/processes; ordinary barge-in cancels foreground speech/generation while preserving unrelated background tasks.
- **Runtime authority over revisions, epochs, and cancellation**: Every task is gated by `task_id` + `revision` so late or superseded results can never override newer user intent.
- **External permission & security boundary**: Read-only default, path containment, write approval gate, live read-only downgrade, `[UNTRUSTED_TOOL_DATA]` prompt-injection fencing, secret scrubbing, and SQLite audit logging.
- **Measured on Tesla T4 (16 GB)**:
  - 4/4 generated broken-project fixtures diagnosed via real read-only tools (`3.2–5.4 s`, prompt injection ignored).
  - Contended foreground TTFT p50: `82.0 ms` with dual-process isolation (`:8765` fg + `:8766` bg) vs `5,511.9 ms` on a single shared slot.
  - Warm STT (`small.en` CUDA FP16): `79–113 ms` (`RTF 0.03–0.07`); warm Piper TTS: `46–129 ms` first chunk (`RTF 0.03–0.04`).

## Quick Start

### 1. Install dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[speech,dev]"
```

For CUDA-accelerated `llama-cpp-python` (CUDA 12.4 wheel):
```bash
.venv/bin/pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

### 2. Generate demo fixtures & run tests
```bash
.venv/bin/python scripts/make_fixtures.py
.venv/bin/pytest -v
```

### 3. Launch Synvello (single command)
```bash
./scripts/run_synvello.sh
```
Open `http://127.0.0.1:8080` in your browser (or run `.venv/bin/synvello-cli` for the terminal vertical slice).

To isolate foreground and background LLM inference into two local processes (recommended on 16 GB+ GPUs to avoid head-of-line blocking) or point background reasoning to a remote OpenAI-compatible API:
```bash
# Terminal 1: foreground server (:8765)
.venv/bin/python scripts/start_llm_server.py --port 8765

# Terminal 2: background server (:8766)
.venv/bin/python scripts/start_llm_server.py --port 8766

# Terminal 3: Synvello server (:8080)
SYNVELLO_LLM_BASE_URL=http://127.0.0.1:8765/v1 \
SYNVELLO_BG_LLM_BASE_URL=http://127.0.0.1:8766/v1 \
.venv/bin/python -m synvello.server.app
```

### 4. Re-run hardware & end-to-end benchmarks
```bash
.venv/bin/python benchmarks/run_benchmarks.py
```

## Documentation

- [Architecture](docs/architecture.md)
- [Permissions & Security Model](docs/permissions.md)
- [Hardware Benchmarks](docs/hardware-benchmarks.md) & [JSON results](benchmarks/results/cascaded_validation.json)
- [Primary-Source Research](docs/research.md)
- [Native Full-Duplex Spike](docs/native-duplex-spike.md)
- [Compute Proposal](docs/compute-proposal.md)
- [Final Engineering Report & Acceptance Table](docs/final-report.md)
- [Progress Log](docs/progress.md)

## License

Apache 2.0 (`LICENSE`).
