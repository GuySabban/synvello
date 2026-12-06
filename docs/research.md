# Synvello Research Notes

Living research document. Every claim is labelled with its evidence tier per `docs/assignment.md` §10:

- **[E1 — Demonstrated experimentally]** Observed directly on this machine with linked evidence.
- **[E2 — Documented by upstream / verified in primary source]** Verified directly in upstream source code, config, paper, or official docs.
- **[E3 — Theoretically feasible]** Engineering inference from inspected code/architecture, not yet tested.
- **[E4 — Unverified assumption]** Not yet checked in source or experiment.

---

## 1. Critical Research Question (§9): Asynchronous Tasks in Continuously Running Full-Duplex Speech Models

> *How can a continuously running conversational model start asynchronous tasks and incorporate their results without restarting or disrupting the conversation?*

All MoshiRAG answers below were verified directly from `kyutai-labs/moshi-rag` source code (`moshi/moshi/models/lm.py`, `moshi/moshi/inference_utils/rag_manager.py`, `moshi/moshi/server_conditioner.py`, `moshi/moshi/reference/llm_reference_generator.py`, `moshi/moshi/conditioners/arc_encoder.py`, `configs/moshirag.json`, `README.md`).

### 1.1 How retrieval requests are initiated, and how external information is represented
- **Triggering [E2]:** `LMModel` defines a special text token `rag_token_id` (`4` in `configs/moshirag.json`). When Moshi's inner-monologue text stream predicts `rag_token_id`, the server invokes `RAGManager.trigger(task_group, wait_steps, handle_reference_fn, context_provider)` (`rag_manager.py:106`).
- **Query representation [E2]:** The back end is text-in/text-out. `LLMReferenceGenerator.process_reference_text()` (`llm_reference_generator.py:112-140`) takes a dialogue transcript formed by combining user ASR text (`user:`) and Moshi's inner-monologue text (`moshi:`), strips any trailing incomplete `moshi:` turn, and sends it to an OpenAI-compatible LLM (`LLMClient`) with a prompt template (`reference_prompt_template.txt` or `_simplified.txt`) to generate concise `reference_text`.
- **Encoded representation [E2]:** `server_conditioner.py` runs the `reference_with_time` conditioner (`type: "multi_arc_encoder"` in `configs/moshirag.json`), which uses a frozen `kyutai/ARC4_Encoder_Llama` backbone (`finetune: false`, 4x token compression via `compress_rates: [-4]`) followed by a learned bridge MLP (`3072 -> 2048 -> 4096`) to produce a sequence tensor of shape `[T, 4096]` aligned to Moshi's 12.5 Hz frame rate.

### 1.2 How retrieved information is injected into model inference
- **Streaming sum injection without restart [E2]:** `LMGen.update_streaming_sum_tensors(tensors)` (`lm.py:729-746`) writes the `[T, dim]` tensor into `state.pending_streaming_sums[b]`. On each subsequent 80 ms inference step, `apply_pending_streaming_sum_condition()` (`lm.py:748-765`) pops `pending[0]` into `state.condition_streaming_sum[b, 0]` (zeroing it once exhausted). Inside `LMModel.forward_text()` (`lm.py:404-410`), `input_ = input_ + streaming_sum_condition` adds the reference embedding directly onto the transformer input stream while the KV cache continues uninterrupted.
- **No session reset required [E2]:** Unlike cascaded LLMs (which rebuild or append to a text prompt), MoshiRAG injects external information into the live temporal transformer stream with zero KV-cache reset.

### 1.3 Can arbitrary agent results replace retrieved knowledge?
- **Mechanically yes, semantically limited [E2 / E3]:** `server_conditioner.py` (`ConditionEncodeRequest`) encodes *any* UTF-8 text string through `reference_with_time` into `[T, 4096]` (`server_conditioner.py:37-40`, `176`). Therefore, an external runtime can encode concise agent findings or status summaries and inject them via `update_streaming_sum_tensors` without modifying model weights **[E2]**.
- **Distribution shift caveat [E3]:** MoshiRAG was fine-tuned on short factual QA reference snippets arriving shortly after `<ret>`. Injecting structured tool statuses, permission denials, or multi-step diagnostic findings is out-of-distribution; the model may ignore, misinterpret, or awkwardly verbalize them without domain-specific fine-tuning.

### 1.4 Multiple pending tasks and repeated delivery
- **Single pending retrieval in upstream code [E2]:** `RAGManager.trigger()` (`rag_manager.py:117`) calls `await self._cancel_and_await_pending()` before creating `self._pending_task`. Furthermore, `LMGen.update_streaming_sum_tensors()` (`lm.py:745`) *overwrites* `state.pending_streaming_sums[b] = t` rather than queuing. Upstream MoshiRAG therefore supports only **one** in-flight retrieval per channel and overwrites any unconsumed streaming-sum tensor if a new one arrives.
- **Repeated delivery across turns [E2]:** Because `pending_streaming_sums` is consumed and zeroed after `T` steps, new reference tensors *can* be injected repeatedly over the course of a conversation (sequentially, once previous frames finish consuming). Supporting concurrent tasks requires an external queue/scheduler (Synvello's runtime) that serializes or merges concise updates before calling `update_streaming_sum_tensors` **[E3]**.

### 1.5 Task status injection and structured instructions from the model
- **Task status injection [E3]:** Possible via the same text-to-`streaming_sum` bridge as an inference-only hack, but unvalidated on MoshiRAG weights.
- **Structured instructions / tool calling [E2]:** **Not supported natively.** MoshiRAG has only a single binary trigger token (`rag_token_id = 4`), not structured function-call syntax, argument schemas, task IDs, or steering/cancellation primitives. Extracting structured delegation/steering/cancellation intents from a full-duplex model requires either (a) an external intent classifier/router running on the streaming ASR + inner-monologue transcripts **[E3]**, or (b) fine-tuning the model with structured control tokens **[E3]**.

### 1.6 Cancellation and steering
- **Upstream cancellation [E2]:** `RAGManager.cancel_pending()` (`rag_manager.py:165-168`) cancels the asyncio task if a new trigger or reset occurs, and `_reset_callback` clears `pending_streaming_sums[b]`.
- **Pending conditioning vs. KV-cache state [E2/E3]:** Clearing `pending_streaming_sums[b]` only prevents *not-yet-consumed* conditioning frames from entering future `forward_text` steps. Once conditioning frames have already been summed into `input_` (`lm.py:410`) and absorbed into the temporal transformer's rolling KV cache, cancellation **cannot undo** that previously injected information without a KV-cache rollback/truncation or session reset.
- **User-initiated steering / cancellation of long tasks [E3]:** Not present in MoshiRAG. Must be owned by an external runtime (Synvello) with task IDs and revision numbers, which cancels/steers the background agent and refuses to inject embeddings from superseded revisions (and issues explicit corrective context if superseded information was already surfaced).

### 1.7 Inference-only changes vs. retraining / fine-tuning
| Capability | Inference-only (external runtime + `streaming_sum`) | Requires fine-tuning / retraining |
| --- | --- | --- |
| Replacing factual retrieval with concise agent summary | Mechanically possible **[E2/E3]** | Needed for reliable grounding on agentic diagnostics **[E3]** |
| Multiple concurrent tasks + revision gating | Handled by external Synvello runtime + serialized injection **[E3]** | Needed if model itself must track multiple task IDs **[E3]** |
| Structured delegation / steer / cancel emission | External transcript router/classifier **[E3]** | Native control tokens & tool schemas **[E2/E3]** |
| Spontaneous surfacing of late results (>10 s later) | External timing gate injects when user pauses **[E3]** | Training with delayed/unsolicited conditioning (currently `start_delay=1.0`, `end_gap=1.0` in `moshirag.json`) **[E2/E3]** |

### 1.8 The Long-Task Problem (§4)
- **Source evidence [E2]:** `README.md:73` states MoshiRAG is sensitive to retrieval delays over ~3 seconds, and `configs/moshirag.json:76-80` configures `rag_time_sampling_params: {start_delay: 1.0, end_gap: 1.0}` during training. MoshiRAG expects reference embeddings to arrive while the model is still inside the same turn (emitting brief pre-RAG lead-in speech).
- **Implication for Synvello [E3]:** When an agent task takes 15–120 seconds (e.g., inspecting a project, running diagnostics), the conversation has moved on. Simply injecting raw facts mid-utterance would either be ignored or cause jarring topic jumps. Synvello solves this architecturally at the runtime layer via **revision-aware delivery gating** and **natural turn-boundary surfacing** (delivering concise, epoch-validated findings only when the user is not speaking and the task revision is still current).

---

## 2. Full-Duplex Model & Hardware Compatibility Analysis

### 2.1 Kyutai Moshi & MoshiRAG
- **MoshiRAG (`kyutai/moshika-rag-pytorch-bf16`, `kyutai/moshika-rag-candle-bf16`) [E2]:**
  - Weights are **bf16 only** (`README.md:45-46, 62`); PyTorch quantization is not supported, requiring ~24 GB VRAM for the front-end Moshi 7B alone, plus `ARC4_Encoder_Llama` conditioner, streaming ASR, and a retrieval LLM (`README.md:62`).
  - License: Python code MIT, Rust code Apache 2.0, model weights **CC-BY 4.0** (`README.md:213-218`).
  - On a **16 GB NVIDIA T4 (compute capability 7.5, no native BF16)**: full MoshiRAG stack cannot fit in 16 GB VRAM **[E2]**.
- **Base Moshi (`kyutai/moshika-candle-q8`, `kyutai/moshika-pytorch-q8`) [E2]:**
  - Rust/Candle and experimental PyTorch int8 (`q8`) checkpoints exist (~8 GB footprint), released under CC-BY 4.0 (`moshi/README.md:79-86`). Candidate for Phase 7 time-boxed spike on T4.

### 2.2 NVIDIA PersonaPlex (`nvidia/personaplex-7b-v1`)
- **Architecture & Checkpoint Compatibility [E2]:**
  - Based on Moshi 7B + Mimi, adds `pin_system_prompt` (keeps voice + text role prompt pinned as attention sink across a 2048-frame / ~2.5 min sliding window, `personaplex/README.md:10, 68-78`, `lm.py:668-735`).
  - **Incompatible with MoshiRAG weights [E2]:** Verified in `personaplex/moshi/moshi/models/lm.py` — PersonaPlex does **not** include `rag_token_id`, `condition_provider`, `fuser`, or `streaming_sum`. Its weights cannot be combined with MoshiRAG without re-training or architectural surgery.
  - **Gated & License [E2]:** Requires accepting the **NVIDIA Open Model License** on Hugging Face and providing `HF_TOKEN` (`personaplex/README.md:44-49, 183`). Per owner instructions (ungated local models only unless requested), PersonaPlex is noted under "Needs owner" if a gated T4 spike is desired later.

---

## 3. Agent Backend Evaluation (Phase 4 Hard Requirement)

**Hard requirement (`docs/assignment.md` §5 Phase 4):** Synvello's runtime must be able to **approve or block every tool call before it executes** (including dynamic mid-task read-only permission downgrades) and **cancel a running task** immediately.

| Candidate | Runtime / Language | Pre-tool Runtime Approval & Dynamic Downgrade | Cancellation & Revision Safety | Assessment |
| --- | --- | --- | --- | --- |
| **OpenClaw** (`openclaw/openclaw`) | Node.js 24+ Gateway daemon (`npm install -g openclaw`) **[E2]** | Policy lives inside OpenClaw's own Gateway; integrating Synvello's Python runtime as a synchronous per-tool gate requires bridging across a Node.js daemon and fighting its own session/gateway control plane **[E2]**. | Gateway-owned sessions, not revision-gated by Synvello's Python runtime **[E2]**. | **Rejected** — heavy Node.js gateway dependency that duplicates Synvello's runtime and makes synchronous mid-task permission downgrade awkward. |
| **Hermes Agent** (`NousResearch/hermes-agent`) | Python monolith (`AIAgent`, `run_agent.py`, profile-scoped `~/.hermes`) **[E2]** | Tightly coupled to its own `HERMES_HOME` profiles, prompt-caching invariants, and internal tool registry (`AGENTS.md:14-24`); mutating tool permissions mid-turn violates its core prompt-caching invariant **[E2]**. | Turn truncation/retry exists for stream drops (`turn_truncation.py`), not an external revision-gated task-cancellation SDK **[E2]**. | **Rejected** — designed as a standalone personal assistant, not an embeddable permission-gated background worker. |
| **Synvello Scoped Tool-Loop Backend** (Custom) | Pure Python `asyncio` + OpenAI-compatible HTTP LLM client **[E2/E3]** | **100% runtime-enforced:** Every tool call passes through `PermissionEngine.authorize(task_id, tool_name, args)` *before* execution, checking live task permissions (read-only downgrade takes effect before the very next tool call) and workspace path containment. | First-class `asyncio.Task` cancellation + `task_revision` check at every step boundary; `steer` supports both live constraint injection and cancel-and-restart with carried-over findings. | **Selected** — clean, zero-friction, 100% auditable, works with local `llama-server` or any OpenAI-compatible API. |

---

## 4. Cascaded Speech & Local LLM Stack Selection (T4 16 GB, Ungated, Apache-2.0 / MIT Compatible)

To fit **STT + LLM + TTS** comfortably inside 15.3 GiB VRAM on the T4 (compute capability 7.5, FP16/INT8/INT4, no native BF16 Tensor Cores) with low latency and zero gated weights:

1. **LLM Server (Separate Process, OpenAI-compatible HTTP API):**
   - `llama-cpp-python[server]` CUDA (`cu124`) with Q4_K_M GGUF has native Turing (sm_75) support and runs as a separate HTTP process (`SYNVELLO_LLM_BASE_URL`), so remote reasoning APIs are a drop-in URL change.
   - **Primary model:** **Qwen2.5-7B-Instruct (Q4_K_M GGUF)** — **Apache 2.0** license, ungated, strong structured JSON/tool-calling reliability, ~4.7 GB VRAM *(estimate — measured in `docs/hardware-benchmarks.md` once loaded)*.
   - **Permissively licensed small instruct alternatives noted (brief evaluation):**
     - `Qwen/Qwen3-4B` (Apache 2.0, ungated; strong reasoning/tool calling, ~2.7 GB Q4_K_M *estimate*; thinking-mode tags must be disabled for low-latency voice turns).
     - `microsoft/Phi-4-mini-instruct` (MIT, 3.8B, ungated; ~2.5 GB Q4_K_M *estimate*; fast conversational latency, slightly weaker strict JSON tool formatting than Qwen2.5-7B).
     - `Qwen/Qwen2.5-3B-Instruct` (**Qwen Research License**, NOT Apache 2.0 — excluded from default stack to maintain Apache-2.0 compatibility).
   - Separate logical sessions: Foreground conversational prompt + concise task summaries vs. Background agent tool-loop session (never sharing raw traces). Foreground latency will be benchmarked both idle and under active background GPU contention.
2. **Streaming Speech-to-Text (STT) + VAD:**
   - **Energy/RMS VAD** (CPU, <0.1 ms/frame *estimate*) for low-latency speech endpointing and barge-in detection (<200 ms target).
   - **faster-whisper** (`base.en`, MIT, CTranslate2 FP16 on CUDA or INT8 on CPU; ~0.5–1.0 GB VRAM *estimate*). Note: `faster-whisper` natively transcribes finite audio segments rather than true frame-by-frame streaming ASR; Synvello distinguishes **buffered utterance transcription** (VAD end-of-speech -> transcribe full utterance) from **windowed incremental transcription** (periodic partial-transcript updates on rolling audio buffers).
3. **Streaming Text-to-Speech (TTS):**
   - **Piper TTS** (`en_US-lessac-medium`, MIT, ONNX Runtime, CPU, ~60 MB RAM *estimate*, sentence-chunk streaming with per-generation cancellation).

### License Summary (Verified against upstream model cards / repos)
| Component | License | Commercial / Redistributable | Weights Committed? |
| --- | --- | --- | --- |
| Synvello runtime & UI | Apache 2.0 | Yes | N/A |
| `Qwen/Qwen2.5-7B-Instruct` (default) | Apache 2.0 | Yes (ungated) | No (downloaded at runtime) |
| `Qwen/Qwen3-4B` (alternative) | Apache 2.0 | Yes (ungated) | No |
| `microsoft/Phi-4-mini-instruct` (alternative) | MIT | Yes (ungated) | No |
| `Qwen/Qwen2.5-3B-Instruct` (excluded) | **Qwen Research License** | Restricted (non-Apache) | No |
| `faster-whisper` / Whisper | MIT | Yes | No |
| `piper-tts` / `en_US-lessac-medium` | MIT | Yes | No |
| Moshi / MoshiRAG (Phase 7 spike) | Code MIT/Apache; Weights CC-BY 4.0 | Attribution required | No |
| PersonaPlex (not run without `HF_TOKEN`) | Code MIT; Weights NVIDIA Open Model | Gated | No |
