# Synvello Architecture

> **Status**: Working cascaded approximation (`native_full_duplex_speech=False`, `simulated_cascaded_duplex=True`). Designed behind a model-independent `InteractionEngine` interface so native full-duplex engines (MoshiRAG / PersonaPlex) can replace the cascaded speech engine without rewriting the asynchronous runtime.

## System Overview

```mermaid
flowchart LR
    subgraph Client["Browser / CLI Client"]
        Mic["Mic / WAV / Text Input"]
        Play["Revision-Aware Audio Playback Queue"]
        UI["Live Transcript, Tasks & Audit UI"]
    end

    subgraph Server["Synvello FastAPI + WebSocket Server (:8080)"]
        VAD["EnergyVAD (Speech Start/End)"]
        STT["Faster-Whisper STT (CUDA FP16, Buffered Utterance)"]
        TTS["Piper Streaming TTS (Sentence Chunks)"]
        RT["SynvelloRuntime (Event Bus, Epochs, Generations, Revisions)"]
        Perm["PermissionEngine (Path Containment, Allowlist, Fencing, Scrubbing)"]
        Mem["SQLite MemoryStore (Sessions, Turns, Tasks, Audit)"]
    end

    subgraph Models["Separate-Process Inference Servers"]
        FG["Foreground LLM Server (:8765)\nQwen2.5-7B-Instruct Q4_K_M"]
        BG["Background LLM Server (:8766 or Remote API)\nQwen2.5-7B-Instruct Q4_K_M"]
    end

    subgraph Agent["Background Agent Layer"]
        Loop["ScopedToolAgentBackend (JSON Tool Loop)"]
        Tools["ScopedToolExecutor (list_dir, read_file, search, write_file, run_command)"]
    end

    Mic --> VAD --> STT --> RT
    RT --> FG
    RT --> TTS --> Play
    RT --> Loop --> BG
    Loop --> Tools
    Tools <--> Perm
    Perm --> Mem
    RT --> Mem
    RT --> UI
```

## Core Architectural Invariants

1. **Foreground / Background Isolation**:
   - Foreground conversation (`CascadedInteractionEngine`) and background execution (`ScopedToolAgentBackend`) use independent `OpenAICompatibleLLMClient` instances and separate conversation histories.
   - Foreground receives only concise task events and final summaries — never raw tool outputs or unrestricted reasoning traces.
   - Running foreground (`:8765`) and background (`:8766`) as separate model server processes eliminates single-slot head-of-line blocking on the T4 (measured contended TTFT p50 drops from `5,511.9 ms` to `82.0 ms`).
2. **Runtime Authority over State, Revisions, and Epochs**:
   - `conversation_epoch` increments on user interruption / barge-in.
   - `generation_id` increments per foreground assistant response; client playback queue discards any audio chunk whose `generation_id` is invalidated or `conversation_epoch < current_epoch`.
   - `task_id` + monotonically increasing `revision` gate every background task update and result delivery. Any late result from a superseded or cancelled revision is rejected before reaching foreground context.
3. **Barge-In vs Emergency Stop**:
   - Ordinary user interruption (`user.interrupt`) cancels only the active foreground generation and flushes playback; unrelated background tasks continue running.
   - `runtime.emergency_stop` immediately cancels foreground generation AND all active background tasks in the session.
4. **External Permission Boundary**:
   - Every tool call passes through `PermissionEngine.authorize_tool_call` before touching the filesystem or subprocesses.
   - Live read-only downgrade (`steer_task(..., downgrade_read_only=True)`) takes effect before the next tool call and is recorded in SQLite.

## Task Lifecycle State Machine

```text
created ──► awaiting_approval (if write/exec requested) ──► queued ──► running
   │                                                           │          │
   │                                                           ▼          ▼
   └──────────────────────────────────────────────────────► cancelled   completed / failed
                                                               ▲
                                                               │ (steer increments revision;
                                                               │  restart=True cancels old rev)
                                                               └── steering_requested / cancelling
```

## Module Map

- `synvello/events/types.py` — Typed `TaskState`, `PermissionMode`, `TaskRecord`, `AuditEntry`, `RuntimeEvent`.
- `synvello/core/runtime.py` — `SynvelloRuntime` event queue, session/epoch/generation tracking, task lifecycle, steering, cancellation, and natural result surfacing.
- `synvello/permissions/engine.py` — Path containment, tool authorization, command allowlist, live read-only downgrade, prompt-injection detection, `[UNTRUSTED_TOOL_DATA]` fencing, secret scrubbing.
- `synvello/agents/` — `AgentBackend`, `ScopedToolExecutor`, `ScopedToolAgentBackend`, `DeterministicAgentBackend`.
- `synvello/models/` — `InteractionEngine`, `CascadedInteractionEngine`, `OpenAICompatibleLLMClient`.
- `synvello/audio/` — `EnergyVAD`, `FasterWhisperSTT`, `PiperStreamingTTS`.
- `synvello/memory/store.py` — Async SQLite persistence (`sessions`, `turns`, `tasks`, `audit_log`, `preferences`).
- `synvello/server/` — FastAPI HTTP/WebSocket server (`app.py`) and terminal CLI (`cli.py`).
- `frontend/` — Browser UI (`index.html`, `styles.css`, `app.js`) with revision-aware audio playback queue.

## Regex Intent Routing Limitations & Semantic Replacement Proposal

Current voice/text task routing (`SynvelloRuntime._route_task_intents`) uses deterministic regular expressions to trigger delegation, read-only downgrade, status queries, and cancellation.

### Observed Limitations
- **ASR homophone fragility**: During the 5-minute live browser run (`sustained_5min_validation.json`), `faster-whisper` (`small.en`) mistranscribed `"diagnose"` as `"Dyke knows"`, causing the delegation regex to miss completely even though the user explicitly asked to read the config and logs.
- **Paraphrase & negation brittleness**: Regexes require maintaining explicit negation guards (e.g. `"don't cancel that task"`) and fail on natural paraphrases such as `"can you look into why the server crashed?"` or `"never mind, leave that running"`.
- **No structured argument extraction**: Regexes cannot reliably extract target paths, permission constraints, or which of multiple active tasks a user is referring to.

### Proposed Replacement (Post-PR #1 Milestone)
Replace regex dispatch with a **two-stage semantic intent router** while keeping `SynvelloRuntime` as the sole authority over permissions and state transitions:
1. **Lightweight Structured Classifier / Function-Calling Router**: Run a fast schema-constrained JSON call (e.g. grammar-constrained local 1B–7B model or embedding + small classifier, target `<80 ms`) emitting `{intent: "chat" | "delegate" | "steer" | "cancel" | "downgrade_read_only" | "status", task_id, goal, confidence}`.
2. **Deterministic Runtime Guardrails**: Require confidence above threshold (or explicit confirmation for destructive/write intents), reject cross-session or invalid transitions inside `SynvelloRuntime`, and fall back to plain conversational chat when confidence is low. Do **not** grant the router direct tool or permission authority.
