# Synvello Engineering Report & Acceptance Validation

Date: 2026-12-06  
Hardware: NVIDIA Tesla T4 (`15,360 MiB` VRAM, `sm_75`), 8 vCPU Xeon, 31 GiB RAM  
Stack: Apache-2.0 `Qwen2.5-7B-Instruct-Q4_K_M` (dual-process `llama-cpp-python`), `faster-whisper` (`small.en`, CUDA FP16), `piper-tts` (`en_US-lessac-medium`), FastAPI/WebSocket, SQLite, vanilla JS browser UI.

## Executive Summary

Synvello's **cascaded approximation** (`native_full_duplex_speech=False`, `simulated_cascaded_duplex=True`) is implemented and validated end-to-end on the T4:
- **Real speech in -> real background read-only tool execution -> concurrent foreground conversation -> real speech out** works end-to-end against 4 generated broken-project fixtures.
- **Runtime authority** over `conversation_epoch`, `generation_id`, `task_id`, `revision`, cancellation, steering, and permissions is enforced outside the LLM and verified by 16 automated race-condition, security, and WebSocket tests (`pytest -v`: 16/16 passed in `1.69 s`).
- **GPU contention discovery**: Sharing a single `llama_cpp.server` slot caused **122x** head-of-line blocking (`45.1 ms` idle -> `5,511.9 ms` contended TTFT p50). Splitting foreground (`:8765`) and background (`:8766`) into two independent processes on the same T4 reduced contended foreground TTFT p50 by **67x** down to **`82.0 ms`** (`12,527 / 15,360 MiB` VRAM with `faster-whisper` co-resident).
- **Live Chrome/T4 end-to-end validation**: Real 16 kHz audio fixtures traversed Chrome mic capture -> server `EnergyVAD` -> `faster-whisper` (`small.en`) -> dual-process `Qwen2.5-7B` -> Piper TTS -> Chrome `HTMLAudioElement` with verified nonzero PulseAudio output. End-of-speech to browser `playing` latency was **`1.529 s` p50 / `2.003 s` p95** (21 samples), PulseAudio onset was **`1.688 s` p50 / `1.944 s` p95** (3 samples), and a single browser session ran continuously for **`319.63 s`** (20 turns, 4 mid-speech interruptions, 1 completed diagnostic, VRAM `10,619 -> 10,711 MiB`).

## Acceptance-Test Table

| # | Requirement / Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Minimal text vertical slice (v2.1 §2): foreground LLM + runtime + background agent + scoped read-only tool + CLI/WebSocket | **PASS** | `synvello/core/runtime.py`, `synvello/server/app.py`, `synvello/server/cli.py`, 4/4 fixtures passed in `benchmarks/results/cascaded_validation.json`. |
| 2 | Real read-only tool execution across >=3 generated fixtures (no pre-seeded causes in prompt) | **PASS** (partial in live browser) | 4/4 fixtures passed in automated benchmark (`3.2–5.4 s`); in live browser run, wrong-port fixture diagnosed accurately (`port 80` permission error), while `fixture_malformed_json` located the right file but misidentified a trailing comma as unquoted `jwt_issuer`. |
| 3 | Target §3 end-to-end voice demo (real speech in, live chat during background task, read-only steer, real speech out) | **PASS** | `benchmarks/results/browser_e2e_validation.json` + `benchmarks/results/cascaded_validation.json` (real browser mic capture -> VAD -> STT -> dual-process LLM -> Piper TTS -> audible Chrome/PulseAudio playback; `1.529 s` p50 / `2.003 s` p95 speech-end-to-playback). |
| 4 | Foreground/background logical & process isolation | **PASS** | Independent `OpenAICompatibleLLMClient` endpoints (`:8765` fg, `:8766` bg or remote `REASONING_API_BASE`), separate histories, concise summaries only. |
| 5 | Race-condition safety (late result after cancel, steer after completion, rapid double-steer, cancel during delivery, concurrent workspaces) | **PASS** | `tests/test_runtime_and_races.py` (7/7 passed) + live browser steering suppressed obsolete `ORANGE DRAFT` and surfaced only `BLUE FINAL`. |
| 6 | Barge-in cancels foreground generation/playback while preserving unrelated background tasks | **PASS** | `test_barge_in_cancels_generation_but_preserves_background_task` + live Chrome voice barge-in paused active audio, discarded 3 queued chunks, and played only the replacement reply. |
| 7 | External permission enforcement, read-only default, write approval gate, live read-only downgrade, path traversal/symlink/command-arg blocks, WS origin & session isolation | **PASS** (1 UI defect) | `tests/test_permissions_and_security.py` (6/6 passed) + `tests/test_server_websocket.py` (3/3 passed) + live running-task downgrade revoked write scope; **defect**: downgrading a task *while still `awaiting_approval`* leaves it stuck at `awaiting_approval · read_only` with `Approve Write` visible. |
| 8 | Prompt-injection fencing & secret scrubbing | **PASS** | `[UNTRUSTED_TOOL_DATA]` fencing + regex/Bearer secret scrubbing unit tests passed + real LLM ignored embedded injection in `fixture_prompt_injection`. |
| 9 | Sustained browser conversation (>= 5 minutes) | **PASS** | `benchmarks/results/sustained_5min_validation.json`: `319.63 s`, 20 user turns, 1 completed diagnostic, 4 active-playback interruptions, 0 unexpected runtime errors, VRAM `10,619 -> 10,711 MiB` (p50 rose `+494 ms` from first to last third as context grew). |
| 10 | Hardware benchmarks including foreground latency under active background GPU contention | **PASS** | `docs/hardware-benchmarks.md` + `benchmarks/results/cascaded_validation.json` (`45.1 ms` idle vs `5,511.9 ms` shared vs `82.0 ms` dual-process). |
| 11 | Native full-duplex speech (MoshiRAG BF16 / PersonaPlex) on current T4 | **NOT SUPPORTED** | T4 has `14.56 GiB` usable VRAM (`sm_75`, no native BF16 Tensor Cores); `nvidia/personaplex-7b-v1` is HF-gated; documented in `docs/native-duplex-spike.md` and `docs/compute-proposal.md`. |
| 12 | True frame-by-frame streaming ASR | **NOT SUPPORTED** | `faster-whisper` runs in `buffered_utterance` mode (VAD end-of-speech -> transcribe); explicitly labelled in `synvello/audio/stt.py` and `docs/research.md`. |

## Known Limitations & Live Validation Findings

1. **Pending-approval read-only downgrade defect**: Calling `Downgrade Read-Only` on a task that is still in `awaiting_approval` transitions its permission mode to `read_only` but leaves the card stuck in `awaiting_approval` with the `Approve Write` button still visible instead of enqueuing it as a read-only task.
2. **Small local model diagnostic accuracy**: `Qwen2.5-7B-Instruct-Q4_K_M` located `fixture_malformed_json/config.json` in live browser testing but misattributed the syntax error (an invalid trailing comma) to unquoted `jwt_issuer`.
3. **Buffered STT recognition sensitivity**: `faster-whisper` (`small.en`) mistranscribed one spoken `"diagnose"` trigger as `"Dyke knows"` during the 5-minute run (preventing regex intent delegation until a differently worded spoken retry succeeded).
4. **Latency drift over long sessions**: End-of-speech-to-playback p50 increased by `+494 ms` from the first third to the last third of the 319.63 s session as conversation history accumulated.
5. **Untested live edge cases & hardware limits**: No physical microphone/speakers exist on the VM (browser-injected 16 kHz fixtures + PulseAudio output were verified instead). In live browser testing, no late post-invalidation WebSocket audio frame arrived and the live model never issued an unauthorized write tool call after downgrade (both paths remain covered by unit tests, not live browser runs).
6. **Hardware ceiling for native full-duplex**: T4 (`15,360 MiB`, `sm_75`) cannot run unquantized BF16 MoshiRAG (`~15.4 GB` estimate) or HF-gated PersonaPlex; see `docs/compute-proposal.md` for L4/A100/H100 tiers.

## Roadmap (Next Milestones)

1. **Windowed Incremental ASR Wrapper**: Add rolling-window partial transcripts over `faster-whisper` (or swap in a native streaming ASR like WhisperLive / Parakeet-TDT) for sub-300 ms partial captions.
2. **Tier 1 GPU (L4 24 GB) Native Full-Duplex Integration**: Implement `MoshiRAGInteractionEngine` behind `synvello/models/interaction.py` with explicit pending-conditioning invalidation + corrective context when information was already consumed into the KV cache.
3. **Configurable Remote Reasoning Backend**: Point `REASONING_API_BASE` / `REASONING_MODEL` at a frontier reasoning model once an API budget is authorized, keeping local foreground voice sub-100 ms.
4. **Expanded Sandboxed Toolset**: Add container-isolated command execution and structured diff previews for approved `READ_WRITE` coding tasks.
