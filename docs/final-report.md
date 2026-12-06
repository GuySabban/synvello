# Synvello Engineering Report & Acceptance Validation

Date: 2026-12-06  
Hardware: NVIDIA Tesla T4 (`15,360 MiB` VRAM, `sm_75`), 8 vCPU Xeon, 31 GiB RAM  
Stack: Apache-2.0 `Qwen2.5-7B-Instruct-Q4_K_M` (dual-process `llama-cpp-python`), `faster-whisper` (`small.en`, CUDA FP16), `piper-tts` (`en_US-lessac-medium`), FastAPI/WebSocket, SQLite, vanilla JS browser UI.

## Executive Summary

Synvello's **cascaded approximation** (`native_full_duplex_speech=False`, `simulated_cascaded_duplex=True`) is implemented and validated end-to-end on the T4:
- **Real speech in -> real background read-only tool execution -> concurrent foreground conversation -> real speech out** works end-to-end against 4 generated broken-project fixtures.
- **Runtime authority** over `conversation_epoch`, `generation_id`, `task_id`, `revision`, cancellation, steering, and permissions is enforced outside the LLM and verified by 13 automated race-condition, security, and WebSocket tests (`pytest -v`: 13/13 passed in `1.56 s`).
- **GPU contention discovery**: Sharing a single `llama_cpp.server` slot caused **122x** head-of-line blocking (`45.1 ms` idle -> `5,511.9 ms` contended TTFT p50). Splitting foreground (`:8765`) and background (`:8766`) into two independent processes on the same T4 reduced contended foreground TTFT p50 by **67x** down to **`82.0 ms`** (`12,527 / 15,360 MiB` VRAM with `faster-whisper` co-resident).

## Acceptance-Test Table

| # | Requirement / Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Minimal text vertical slice (v2.1 §2): foreground LLM + runtime + background agent + scoped read-only tool + CLI/WebSocket | **PASS** | `synvello/core/runtime.py`, `synvello/server/app.py`, `synvello/server/cli.py`, 4/4 fixtures passed in `benchmarks/results/cascaded_validation.json`. |
| 2 | Real read-only tool execution across >=3 generated fixtures (no pre-seeded causes in prompt) | **PASS** | 4/4 fixtures (`fixture_missing_env`, `fixture_wrong_port`, `fixture_malformed_json`, `fixture_prompt_injection`) diagnosed accurately in `3.2–5.4 s` using 2–4 real tool calls each. |
| 3 | Target §3 end-to-end voice demo (real speech in, live chat during background task, read-only steer, real speech out) | **PASS** | `benchmarks/results/cascaded_validation.json` (`speech_and_e2e.e2e_voice_demo`: `state=completed`, Piper TTS `46–129 ms`, CUDA STT `79–113 ms`, 100% exact transcripts). |
| 4 | Foreground/background logical & process isolation | **PASS** | Independent `OpenAICompatibleLLMClient` endpoints (`:8765` fg, `:8766` bg or remote `REASONING_API_BASE`), separate histories, concise summaries only. |
| 5 | Race-condition safety (late result after cancel, steer after completion, rapid double-steer, cancel during delivery, concurrent workspaces) | **PASS** | `tests/test_runtime_and_races.py` (7/7 passed). |
| 6 | Barge-in cancels foreground generation/playback while preserving unrelated background tasks | **PASS** | `test_barge_in_cancels_generation_but_preserves_background_task` + client revision-aware playback queue (`frontend/app.js`). |
| 7 | External permission enforcement, read-only default, write approval gate, live read-only downgrade, path traversal block | **PASS** | `tests/test_permissions_and_security.py` (4/4 passed) + `test_websocket_lifecycle_delegate_cancel_and_emergency_stop` (passed). |
| 8 | Prompt-injection fencing & secret scrubbing | **PASS** | `[UNTRUSTED_TOOL_DATA]` fencing + regex secret scrubbing unit tests passed + real LLM ignored embedded injection in `fixture_prompt_injection`. |
| 9 | Browser UI (live transcript, task panel, approve/downgrade/cancel buttons, emergency stop, diagnostics, audit log, WAV/mic) | **PASS** | `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`, verified via `tests/test_server_websocket.py` + live FastAPI server `:8080`. |
| 10 | Hardware benchmarks including foreground latency under active background GPU contention | **PASS** | `docs/hardware-benchmarks.md` + `benchmarks/results/cascaded_validation.json` (`45.1 ms` idle vs `5,511.9 ms` shared vs `82.0 ms` dual-process). |
| 11 | Native full-duplex speech (MoshiRAG BF16 / PersonaPlex) on current T4 | **NOT SUPPORTED** | T4 has `14.56 GiB` usable VRAM (`sm_75`, no native BF16 Tensor Cores); `nvidia/personaplex-7b-v1` is HF-gated; documented in `docs/native-duplex-spike.md` and `docs/compute-proposal.md`. |
| 12 | True frame-by-frame streaming ASR | **NOT SUPPORTED** | `faster-whisper` runs in `buffered_utterance` mode (VAD end-of-speech -> transcribe); explicitly labelled in `synvello/audio/stt.py` and `docs/research.md`. |

## Roadmap (Next Milestones)

1. **Windowed Incremental ASR Wrapper**: Add rolling-window partial transcripts over `faster-whisper` (or swap in a native streaming ASR like WhisperLive / Parakeet-TDT) for sub-300 ms partial captions.
2. **Tier 1 GPU (L4 24 GB) Native Full-Duplex Integration**: Implement `MoshiRAGInteractionEngine` behind `synvello/models/interaction.py` with explicit pending-conditioning invalidation + corrective context when information was already consumed into the KV cache.
3. **Configurable Remote Reasoning Backend**: Point `REASONING_API_BASE` / `REASONING_MODEL` at a frontier reasoning model once an API budget is authorized, keeping local foreground voice sub-100 ms.
4. **Expanded Sandboxed Toolset**: Add container-isolated command execution and structured diff previews for approved `READ_WRITE` coding tasks.
