# Synvello Progress Log

## 2026-12-06 — Final Milestone (Phases 0–8 Complete)

- **Phase 0 (Environment & Research)**:
  - Configured repository blueprint with `github.com/CognitionAI/actions/setup-nvidia-driver@main` and verified Tesla T4 (`nvidia-driver-580-server`, CUDA 13.0, PyTorch `2.6.0+cu124`, FP16 matmul).
  - Completed primary-source research on MoshiRAG, Moshi, PersonaPlex, OpenClaw, and Hermes Agent (`docs/research.md`).
  - Corrected Qwen2.5-3B licensing (Qwen Research License -> switched default to Apache-2.0 `Qwen2.5-7B-Instruct-Q4_K_M`), labelled all estimates explicitly, and documented pending-conditioning vs consumed-KV-cache cancellation semantics for MoshiRAG.
- **Phases 1–2 (Minimal Vertical Slice & Runtime Tests)**:
  - Built `SynvelloRuntime` (`synvello/core/runtime.py`), `PermissionEngine` (`synvello/permissions/engine.py`), `MemoryStore` (`synvello/memory/store.py`), `ScopedToolExecutor` + `ScopedToolAgentBackend` (`synvello/agents/`), `CascadedInteractionEngine` (`synvello/models/`), FastAPI/WebSocket server (`synvello/server/app.py`), CLI (`synvello/server/cli.py`), and 4 generated fixtures (`scripts/make_fixtures.py`).
  - Verified 11 runtime race-condition & security unit tests + 2 FastAPI/WebSocket integration tests (`13/13 passed` in `1.56 s`).
- **Phases 3–6 (Speech Pipeline, Browser UI, Real LLM & Contention Benchmarks)**:
  - Built browser UI (`frontend/index.html`, `styles.css`, `app.js`) with revision-aware audio playback queue invalidation, live task controls, approval gate, diagnostics, and audit log.
  - Validated `Qwen2.5-7B-Instruct-Q4_K_M` on T4 against all 4 real tool fixtures (`4/4 matched`, `3.2–5.4 s`, prompt injection ignored).
  - Measured GPU contention: shared single-slot server `5,511.9 ms` contended fg TTFT p50 vs **`82.0 ms`** with isolated dual processes (`:8765` fg + `:8766` bg) on the same T4 (`12,527 / 15,360 MiB` VRAM with `faster-whisper` co-resident).
  - Validated full §3 voice demo end-to-end with real Piper TTS (`46–129 ms` warm first chunk, RTF `0.03–0.04`) and `faster-whisper` CUDA FP16 STT (`79–113 ms` warm, RTF `0.03–0.07`, 100% exact transcripts) + `2.01 ms` task cancellation ack.
- **Phase 7 (Time-Boxed Native Full-Duplex Spike)**:
  - Verified T4 `sm_75` (`14.56 GiB` usable VRAM) cannot run unquantized `kyutai/moshiko-pytorch-bf16` (~15.4 GB estimate) or gated `nvidia/personaplex-7b-v1` (requires `HF_TOKEN` + NVIDIA Open Model License). Documented in `docs/native-duplex-spike.md` and `docs/compute-proposal.md`.
- **Phase 8 (Reproducible Delivery & PR)**:
  - Added `Dockerfile`, `.dockerignore`, `scripts/run_synvello.sh`, `docs/architecture.md`, `docs/permissions.md`, `docs/hardware-benchmarks.md`, `docs/compute-proposal.md`, `docs/final-report.md`, and updated `README.md`.
