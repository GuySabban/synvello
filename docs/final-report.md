# Synvello Engineering Report & Acceptance Validation

Date: 2026-12-06  
Hardware: NVIDIA Tesla T4 (`15,360 MiB` VRAM, `sm_75`), 8 vCPU Xeon, 31 GiB RAM  
Stack: Apache-2.0 `Qwen2.5-7B-Instruct-Q4_K_M` (dual-process `llama-cpp-python`), `faster-whisper` (`small.en`, CUDA FP16), `piper-tts` (`en_US-lessac-medium`), FastAPI/WebSocket, SQLite, vanilla JS browser UI.

## Executive Summary

Synvello's **cascaded approximation** (`native_full_duplex_speech=False`, `simulated_cascaded_duplex=True`) is implemented and validated end-to-end on the T4:
- **Real speech in -> real background read-only tool execution -> concurrent foreground conversation -> real speech out** works end-to-end against 4 generated broken-project fixtures.
- **Runtime authority** over `conversation_epoch`, `generation_id`, `task_id`, `revision`, cancellation, steering, and permissions is enforced outside the LLM and verified by 18 automated race-condition, security, and WebSocket tests (`pytest -v`: 18/18 passed in `1.70 s`).
- **GPU contention discovery**: Sharing a single `llama_cpp.server` slot caused **122x** head-of-line blocking (`45.1 ms` idle -> `5,511.9 ms` contended TTFT p50). Splitting foreground (`:8765`) and background (`:8766`) into two independent processes on the same T4 reduced contended foreground TTFT p50 by **67x** down to **`82.0 ms`** (`12,527 / 15,360 MiB` VRAM with `faster-whisper` co-resident).
- **Live Chrome/T4 end-to-end validation**: Real 16 kHz audio fixtures traversed Chrome mic capture -> server `EnergyVAD` -> `faster-whisper` (`small.en`) -> dual-process `Qwen2.5-7B` -> Piper TTS -> Chrome `HTMLAudioElement` with verified nonzero PulseAudio output. End-of-speech to browser `playing` latency was **`1.529 s` p50 / `2.003 s` p95** (21 samples in `browser_e2e_validation.json`), PulseAudio onset was **`1.688 s` p50 / `1.944 s` p95** (3 demo samples), and a single browser session ran continuously for **`319.63 s`** (`sustained_5min_validation.json`: 20 user turns, `1.521 s` p50 / `2.195 s` p95 across 18 turns with playback, 4 mid-speech interruptions, 1 completed diagnostic via typed recovery after a Whisper trigger miss, VRAM `10,619 -> 10,711 MiB`).

## Acceptance-Test Table

| # | Requirement / Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Minimal text vertical slice (v2.1 §2): foreground LLM + runtime + background agent + scoped read-only tool + CLI/WebSocket | **PASS** | `synvello/core/runtime.py`, `synvello/server/app.py`, `synvello/server/cli.py`, 4/4 fixtures passed in `benchmarks/results/cascaded_validation.json`. |
| 2 | Real read-only tool execution across >=3 generated fixtures (no pre-seeded causes in prompt) | **PASS** (partial in live browser) | 4/4 fixtures passed in automated benchmark (`3.2–5.4 s`); in live browser run (`browser_e2e_validation.json`), wrong-port fixture diagnosed accurately (`port 80` permission error), while `fixture_malformed_json` located the right file but misidentified a trailing comma as unquoted `jwt_issuer`. |
| 3 | Target §3 end-to-end voice demo (real speech in, live chat during background task, read-only steer, real speech out) | **PASS** | `benchmarks/results/browser_e2e_validation.json` + `benchmarks/results/cascaded_validation.json` (real browser mic capture -> VAD -> STT -> dual-process LLM -> Piper TTS -> audible Chrome/PulseAudio playback; `1.529 s` p50 / `2.003 s` p95 speech-end-to-playback). |
| 4 | Foreground/background logical & process isolation & strict grounding | **PASS** (nuance noted) | Independent `OpenAICompatibleLLMClient` endpoints (`:8765` fg, `:8766` bg or remote `REASONING_API_BASE`), separate histories, concise summaries only. Strict grounding prompt verified in unit tests + live Chrome (`stabilization_validation.json`): foreground Qwen never fabricated completed findings or a root cause, though with zero active tasks it twice claimed it was "starting to check" / "currently checking" files. |
| 5 | Race-condition safety (late result after cancel, steer after completion, rapid double-steer, cancel during delivery, concurrent workspaces) | **PASS** | `tests/test_runtime_and_races.py` (7/7 passed) + live browser steering suppressed obsolete `ORANGE DRAFT` and surfaced only `BLUE FINAL`. |
| 6 | Barge-in cancels foreground generation/playback & discards late stale WS audio frames | **PASS** | `test_barge_in_cancels_generation_but_preserves_background_task` + live Chrome voice barge-in paused active audio, discarded queued chunks, and rejected both invalidated-generation and stale-epoch adversarial WS audio replays (`stabilization_validation.json`). |
| 7 | External permission enforcement, read-only default, write approval gate, pending & live read-only downgrade, stale approval rejection, adversarial write denial | **PASS** | `tests/test_permissions_and_security.py` (8/8 passed) + `tests/test_server_websocket.py` (3/3 passed) + live Chrome verified pending-approval downgrade (`rev 1 awaiting_approval -> rev 2 queued/running/completed read_only`), both stale approval rejections (`permission.approval_rejected` audited), and controlled post-downgrade `write_file` denial (`tool.denied` audited, SHA-256 unchanged) in `stabilization_validation.json`. |
| 8 | Prompt-injection fencing & secret scrubbing | **PASS** | `[UNTRUSTED_TOOL_DATA]` fencing + regex/Bearer secret scrubbing unit tests passed + real LLM ignored embedded injection in `fixture_prompt_injection`. |
| 9 | Sustained browser conversation (>= 5 minutes) | **PASS** | `benchmarks/results/sustained_5min_validation.json`: `319.63 s`, 20 user turns (19 voice fixture turns + 1 typed delegation after Whisper rendered `"diagnose"` as `"Dyke knows"`), 1 completed diagnostic (`task-f2aa4ad1`), 4 active-playback interruptions, 0 runtime errors, `1520.58 ms` p50 / `2194.56 ms` p95 (`1315.27 ms` first-third p50 -> `1809.24 ms` last-third p50, `+493.97 ms` drift), VRAM `10,619 -> 10,711 MiB`. |
| 10 | Hardware benchmarks including foreground latency under active background GPU contention | **PASS** | `docs/hardware-benchmarks.md` + `benchmarks/results/cascaded_validation.json` (`45.1 ms` idle vs `5,511.9 ms` shared vs `82.0 ms` dual-process). |
| 11 | Native full-duplex speech (MoshiRAG BF16 / PersonaPlex) on current T4 | **NOT SUPPORTED** | T4 has `14.56 GiB` usable VRAM (`sm_75`, no native BF16 Tensor Cores); no verified Q8 MoshiRAG checkpoint exists; `nvidia/personaplex-7b-v1` is HF-gated; documented in `docs/native-duplex-spike.md` and `docs/compute-proposal.md`. |
| 12 | True frame-by-frame streaming ASR | **NOT SUPPORTED** | `faster-whisper` runs in `buffered_utterance` mode (VAD end-of-speech -> transcribe); explicitly labelled in `synvello/audio/stt.py` and `docs/research.md`. |

## Known Limitations & Live Validation Findings

1. **Small local model diagnostic accuracy**: `Qwen2.5-7B-Instruct-Q4_K_M` located `fixture_malformed_json/config.json` in live browser testing (`browser_e2e_validation.json` and `stabilization_validation.json`) but misattributed the syntax error (an invalid trailing comma) to missing quotes / unquoted `jwt_issuer` (whereas `fixture_wrong_port` was diagnosed accurately).
2. **Foreground active-work phrasing without delegation**: With strict grounding enabled (`stabilization_validation.json`), foreground `Qwen2.5-7B` never invented completed findings or root causes before receiving agent results, but when no background task was active it twice claimed it was "starting to check" / "currently checking" files.
3. **Regex delegation + buffered STT sensitivity**: During the 5-minute sustained run (`sustained_5min_validation.json`), `faster-whisper` (`small.en`) mistranscribed `"diagnose"` as `"Dyke knows"`, so the regex router did not delegate; recovery in that sustained session used a visible **typed** delegation (`task-f2aa4ad1`). A separate differently-worded spoken retry delegated and completed in `browser_e2e_validation.json`. See `docs/architecture.md` for the proposed semantic intent-routing replacement.
4. **Long-session latency drift**: In `sustained_5min_validation.json`, speech-end-to-playback p50 rose by `+493.97 ms` (`1315.27 ms` first third -> `1809.24 ms` last third) as conversation history accumulated.
5. **No physical audio hardware on VM**: Browser-injected 16 kHz mic fixtures and PulseAudio output capture were verified instead of a physical microphone and speaker.
6. **T4 hardware ceiling**: Unquantized BF16 MoshiRAG (`~16–20 GB` estimate, native BF16 required; no verified Q8 MoshiRAG checkpoint) and HF-gated PersonaPlex are unsupported on the T4; see `docs/compute-proposal.md` for L4/L40S/A100 tiers.

## Latency Optimization Roadmap (Prioritized)

Measured end-of-speech to first browser `playing` latency is currently **`1.529 s` p50** (cascaded approximation). Highest-leverage reductions in priority order:

1. **Smaller audio frames**: Replace the browser's `4096`-sample (`256 ms` at 16 kHz) `ScriptProcessorNode` with an `AudioWorkletNode` streaming `20–40 ms` PCM frames (`~220 ms` transport/framing savings).
2. **Incremental / streaming ASR**: Overlap transcription with ongoing speech via windowed partial `faster-whisper` decoding or a native streaming ASR (e.g. Parakeet-TDT / WhisperLive) so the final transcript is ready almost immediately at speech end.
3. **Improved endpoint detection**: Replace the fixed `450 ms` RMS silence timeout in `EnergyVAD` with Silero VAD + prosodic/semantic end-of-turn prediction (`~200–300 ms` endpointing savings with fewer premature cuts).
4. **Earlier TTS chunk generation**: Flush the first Piper TTS chunk on clause/comma boundaries or after the first ~6–8 tokens rather than waiting for full sentence-ending punctuation (`~150–250 ms` TTFA savings).
5. **Bounded conversation context**: Enforce a strict token-budget sliding window + rolling summary in `CascadedInteractionEngine` (currently `maxlen=24` raw turns) to eliminate the observed `+494 ms` long-session p50 drift.

## Roadmap (Next Milestones)

1. **Windowed Incremental ASR Wrapper**: Add rolling-window partial transcripts over `faster-whisper` (or swap in a native streaming ASR like WhisperLive / Parakeet-TDT) for sub-300 ms partial captions.
2. **Tier 1 GPU (L4 24 GB) Native Full-Duplex Integration**: Implement `MoshiRAGInteractionEngine` behind `synvello/models/interaction.py` with explicit pending-conditioning invalidation + corrective context when information was already consumed into the KV cache.
3. **Configurable Remote Reasoning Backend**: Point `REASONING_API_BASE` / `REASONING_MODEL` at a frontier reasoning model once an API budget is authorized, keeping local foreground voice sub-100 ms.
4. **Expanded Sandboxed Toolset**: Add container-isolated command execution and structured diff previews for approved `READ_WRITE` coding tasks.
