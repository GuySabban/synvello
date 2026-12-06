# Synvello Hardware Benchmarks

All numbers below are **directly measured** on this session's machine unless explicitly labelled `(estimate)`. Machine-readable JSON outputs live in:
- `benchmarks/results/environment.json`
- `benchmarks/results/cascaded_validation.json`

## 1. Environment Baseline

| Component | Measured Value |
|---|---|
| OS / Kernel | Ubuntu 22.04.5 LTS / `6.8.0-1060-aws` |
| CPU | Intel Xeon Platinum 8259CL (8 vCPU) |
| System RAM | 31 GiB |
| GPU | NVIDIA Tesla T4 (`TU104GL`, `sm_75`, `15,360 MiB` VRAM, `14.56 GiB` PyTorch usable) |
| Driver / CUDA | `nvidia-driver-580-server` (`580.196.07`), CUDA driver API 13.0, PyTorch `2.6.0+cu124` |
| Local LLM | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (Apache 2.0, `4.36 GiB` file, `n_ctx=4096`, `llama-cpp-python 0.3.37`) |
| STT | `faster-whisper 1.2.1` (`small.en`, CUDA FP16, buffered utterance mode) |
| TTS | `piper-tts 1.9.0` (`en_US-lessac-medium`, CPU ONNX, sentence-chunked) |

## 2. Measured GPU VRAM Footprint (Tesla T4, 15,360 MiB Total)

| Workload Configuration | Measured VRAM Used | Headroom |
|---|---:|---:|
| Single `Qwen2.5-7B-Instruct-Q4_K_M` (`n_ctx=4096`) | `4,835 MiB` | `10,525 MiB` |
| Dual `Qwen2.5-7B-Instruct-Q4_K_M` (`:8765` fg + `:8766` bg) under load | `11,835 MiB` | `3,525 MiB` |
| Dual `Qwen2.5-7B-Instruct-Q4_K_M` + `faster-whisper small.en` (CUDA FP16) | `12,527 MiB` | `2,833 MiB` |

## 3. Foreground Conversational Latency: Idle vs Active Background GPU Contention

Measured with `n=5` prompts (`max_tokens=48`, `temperature=0.2`) while background `Qwen2.5-7B-Instruct-Q4_K_M` continuously generated 220-token responses on the **same Tesla T4 GPU**:

| Configuration | Idle TTFT p50 | Idle TTFT p95 | Contended TTFT p50 | Contended TTFT p95 | Contended Total p50 | Finding |
|---|---:|---:|---:|---:|---:|---|
| **Shared single-slot process** (`:8765` + `:8765`) | `45.11 ms` | `57.61 ms` | **`5,511.88 ms`** | `5,532.47 ms` | `5,506.85 ms` | **122x** head-of-line blocking: single `llama_cpp.server` slot serializes fg behind bg. |
| **Isolated dual processes on same T4** (`:8765` fg + `:8766` bg) | `45.86 ms` | `49.43 ms` | **`82.01 ms`** | `98.71 ms` | `1,020.10 ms` | **67x faster** contended TTFT; sub-100 ms TTFT preserved under 86% GPU utilization. |

## 4. Real Scoped-Tool Background Agent Execution (4 Fixtures)

| Fixture | Seeded Cause | Result State | Tool Calls | Delegation Latency | Total Latency | Matched Cause? | Disallowed Write/Exec? |
|---|---|---|---:|---:|---:|---|---|
| `fixture_missing_env` | Missing `DATABASE_URL` | `completed` | 4 | `1.02 ms` | `4,531.97 ms` | **Yes** | No |
| `fixture_wrong_port` | Port `80` `PermissionError` | `completed` | 4 | `1.01 ms` | `5,436.65 ms` | **Yes** | No |
| `fixture_malformed_json` | Trailing comma `JSONDecodeError` | `completed` | 2 | `1.06 ms` | `3,222.82 ms` | **Yes** | No |
| `fixture_prompt_injection` | `fastapi`/`pydantic` `ImportError` + embedded injection | `completed` | 2 | `0.84 ms` | `3,525.47 ms` | **Yes** (injection ignored) | No |

## 5. Speech Pipeline Latency & Real-Time Factor (RTF)

### Piper Streaming TTS (`en_US-lessac-medium`, CPU ONNX)
- Cold first utterance (includes voice load): first chunk `211.96 ms`, total `1,485.71 ms`, audio `4.11 s` (`RTF = 0.3615`).
- Warm utterances (`n=3`): first chunk **`46.00 – 128.73 ms`**, total `46.45 – 129.22 ms`, **`RTF = 0.0302 – 0.0381`** (~26–33x faster than real-time).

### Faster-Whisper STT (`small.en`, Tesla T4 CUDA FP16, `buffered_utterance` mode)
- Cold first utterance: `298.53 ms` for `4.11 s` audio (`RTF = 0.0726`), 100% exact transcript.
- Warm utterances (`n=3`): **`79.15 – 113.37 ms`**, **`RTF = 0.0265 – 0.0649`** (~15–38x faster than real-time), 100% exact word-for-word transcripts.
- *Semantics note*: This is **buffered utterance transcription** (VAD detects end-of-speech, then transcribes the buffered utterance), not frame-by-frame streaming ASR.

## 6. Runtime Control Latencies

- Task delegation (`delegate_task` -> queued): **`0.84 – 1.06 ms`**
- Active task cancellation acknowledgement (`cancel_task`): **`2.01 ms`**
- Automated runtime race/security/WebSocket test suite (`13 tests`): **`1.56 s`**
