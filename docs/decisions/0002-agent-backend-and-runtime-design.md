# 0002: Scoped Tool-Loop Agent Backend and Separate-Process Inference Architecture

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Per `docs/assignment.md` §5 Phase 4, Synvello's runtime must be able to:
1. Approve or block every tool call *before* execution, including mid-task permission downgrades (e.g., user says "don't modify anything" while a task is already running).
2. Cancel a running task immediately and prevent obsolete results from entering the conversation.

We evaluated OpenClaw and Hermes Agent from their primary source repositories (`docs/research.md` §3). Both are full personal-assistant platforms with their own control planes (OpenClaw is a Node.js 24+ Gateway daemon; Hermes Agent is a profile-scoped monolith whose core invariant forbids mutating toolsets mid-turn to preserve prompt caching).

Per `docs/assignment.md` §6 and `docs/amendment-v2.1.md` §2, model servers must run as separate processes addressed by URL, and foreground conversation must be logically independent from background reasoning.

## Decision

1. **Agent backend:** Implement a clean, typed, `asyncio`-based `ScopedToolAgentBackend` inside `synvello/agents/` alongside a deterministic `DeterministicAgentBackend` for unit/race-condition testing. Every tool invocation passes synchronously through `PermissionEngine.authorize(task, tool_name, args)` before execution, writes an immutable audit log entry, and checks `task_revision` + cancellation state between steps.
2. **Steering:** Support live constraint updates (downgrading permissions immediately before the next tool call and injecting the new constraint into the running loop) as well as revision-incrementing cancel-and-restart with carried-over findings when the user changes the task goal.
3. **Inference separation:** Run the local LLM behind a separate OpenAI-compatible HTTP server process (`SYNVELLO_LLM_BASE_URL`), with optional independent configuration for the background reasoning model (`REASONING_API_BASE` / `REASONING_MODEL`). Both foreground and background use completely separate logical sessions and context windows.
4. **End-to-end revision-aware invalidation (v2.1 §3):** Track `session_id`, `conversation_epoch`, `generation_id`, `task_id`, and `task_revision` across runtime, speech pipeline, WebSocket protocol, and browser playback queue so stale generations, audio chunks, and task results are deterministically dropped.

## Consequences

- Full control over pre-tool permission enforcement, workspace containment, secret scrubbing, and prompt-injection defenses.
- Zero impedance mismatch with external agent daemons.
- Switching from local `llama-server` to a remote reasoning API (or swapping the cascaded interaction engine for a native full-duplex engine) requires only configuration or adapter changes, with no runtime rewrite.
