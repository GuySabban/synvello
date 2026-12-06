# Progress

Read this first after any restart. Update it at every milestone and before any long-running operation.

## Current phase

**Phase 0 (Environment check & bounded research): In progress** — research and architecture decisions complete; NVIDIA T4 driver (`nvidia-driver-580-server`) installing in current session and added to repository blueprint.

## What works

Nothing running yet (entering v2.1 Step 2: minimal text-based vertical slice next).

| Capability | Result | Evidence |
| --- | --- | --- |
| Primary-source research (MoshiRAG, Moshi, PersonaPlex, OpenClaw, Hermes) | DONE | [docs/research.md](research.md) |
| NVIDIA driver blueprint (`setup-nvidia-driver@main`) | SAVED | Approved in Devin repo blueprint |

## Blocked

None.

## Needs owner

Steps the agent must not do itself (accepting licenses, creating accounts, spending money, publishing, submitting applications):

- **Hugging Face token (`HF_TOKEN`)** — Optional. Not required for the ungated cascaded stack (Qwen2.5, faster-whisper, Kokoro/Piper) or ungated Moshi q8 weights. Only needed if the owner later wants to run gated models such as NVIDIA PersonaPlex (`nvidia/personaplex-7b-v1`, requires accepting the NVIDIA Open Model License).
- **Compute grant / stronger GPU procurement** — Will be supported by `docs/compute-proposal.md` once T4 benchmarks are complete.

## Decisions

- [0001: Cascaded prototype first, native full-duplex as a time-boxed experiment](decisions/0001-cascaded-first.md)
- [0002: Scoped tool-loop agent backend and separate-process inference architecture](decisions/0002-agent-backend-and-runtime-design.md)

## Implementation Plan (v2.1 Priority Order)

1. **Phase 0 — Environment & Research (current):** Verify NVIDIA T4 (`nvidia-smi` + PyTorch CUDA), record hardware baseline in `docs/hardware-benchmarks.md`, finalize `docs/research.md`.
2. **Step 2 (v2.1 §1) — Minimal Text-Based Vertical Slice:**
   - Package layout: `synvello/{core,events,models,agents,audio,memory,permissions,server}`, `frontend/`, `scripts/`, `tests/`, `benchmarks/`, `experiments/`.
   - Core runtime (`synvello/core/runtime.py`): session/epoch/generation/task/revision tracking, typed lifecycle (`Created -> Awaiting approval -> Queued -> Running -> Steering requested -> Cancelling -> Cancelled/Completed/Failed`), bounded queues, natural delivery gating.
   - Permissions (`synvello/permissions/`): workspace containment, read-only default, live mid-task read-only downgrade, secret scrubbing, audit log, prompt-injection tests.
   - Memory (`synvello/memory/`): SQLite persistence for sessions, tasks, and audit logs.
   - Agents (`synvello/agents/`): `DeterministicAgentBackend` (tests) + `ScopedToolAgentBackend` (real LLM + scoped tools `list_dir`, `read_file`, `search`, `write_file`, allowlisted `run_command`).
   - Fixtures (`scripts/make_fixtures.py`): 4 seeded startup-failure demo projects (missing env var, wrong port, malformed JSON config, incompatible dependency + prompt-injection file).
   - Server & minimal UI: FastAPI + WebSocket server + browser client + CLI client.
   - Full pytest suite covering §7 race conditions, permission downgrade, prompt injection, and end-to-end text vertical slice.
3. **Step 3 (v2.1 §3) — Streaming Speech Pipeline & Barge-In:**
   - Separate local LLM server (`llama-server` / `llama-cpp-python` OpenAI-compatible HTTP server with Qwen2.5-3B-Instruct Q4_K_M on T4).
   - Streaming STT (`faster-whisper` + Silero VAD) and streaming TTS (`kokoro` or `piper-tts`).
   - InteractionEngine abstract interface with explicit capability flags (`cascaded approximation, not native full-duplex`).
   - End-to-end generation-ID invalidation and client playback queue flush on barge-in.
4. **Step 4 — Complete Browser UI & §3 Demonstration:**
   - Full browser interface (connect/disconnect, mic/recorded audio fixture upload, streaming playback, listening/speaking indicators, transcript, active tasks, cancel/steer, permission approval modal, emergency stop, model/health diagnostics).
   - Run §3 demonstration end-to-end across all fixtures with real speech in/out and real tool execution; verify with Playwright.
5. **Step 5 — Validation, Security & Benchmarks:**
   - Measure p50/p95 latencies, RTF, VRAM/CPU/RAM, extended session stability; save JSON + `docs/hardware-benchmarks.md`.
6. **Step 6 — Time-Boxed Native Full-Duplex Spike (Phase 7):**
   - Attempt Moshi (`kyutai/moshika-candle-q8` or `moshi` PyTorch) on T4 within time box; record honest measurements/bottlenecks.
7. **Step 7 — Delivery (Phase 8):**
   - `Dockerfile`, `docs/compute-proposal.md`, `docs/architecture.md`, `docs/setup.md`, `docs/roadmap.md`, acceptance-test table, final engineering report, PR.

## Next steps

1. Verify `nvidia-smi` once driver installation finishes, install PyTorch CUDA + project venv, verify `torch.cuda.is_available()`.
2. Record verified environment baseline in `docs/hardware-benchmarks.md`.
3. Build and test the minimal text-based vertical slice (Step 2).
