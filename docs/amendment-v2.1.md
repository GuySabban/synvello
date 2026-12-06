# Synvello v2.1 — Architectural and Execution Amendment

This amendment supplements [assignment.md](assignment.md). Where instructions conflict, follow this amendment.

## 1. Build the smallest vertical slice first

After environment inspection and initial research, build a minimal text-based implementation connecting:

- A conversational LLM.
- The Synvello asynchronous runtime.
- A separate background agent.
- One genuine permission-scoped read-only tool.
- Task status, steering, cancellation and result delivery.
- A minimal browser or terminal interface.

Validate this end to end before integrating the complete speech pipeline.

## 2. Preserve independent conversation and cognition

- Foreground conversational model and background reasoning agent must be logically independent (separate logical sessions and task contexts), even when sharing model weights or an inference server.
- Background tasks must not block foreground inference.
- Foreground model receives concise task events and relevant findings, never unrestricted background reasoning traces or raw tool outputs.

## 3. End-to-end revision-aware invalidation

Track `session_id`, `conversation_epoch`, `generation_id`, `task_id`, and `task_revision`.
When the user interrupts, cancels, or changes instructions:
- Invalidate superseded response generations.
- Cancel obsolete LLM and TTS requests where supported.
- Discard invalidated audio chunks, including chunks already queued for playback.
- Prevent stale task results from entering new conversation context.
- Reject late events belonging to cancelled or superseded generations.
- Preserve valid background tasks during ordinary conversational interruptions.

## 4. Provisional performance targets

Aspirational engineering targets (measure p50 and p95; never fabricate or compromise correctness):
- Median end-of-user-speech to first audible response: < 800 ms
- Interruption detection to playback silence: < 200 ms
- Real-time factor (RTF) for speech processing: < 1.0
- Task cancellation acknowledgement: < 200 ms
- Background result to conversational-context availability: < 1 s
- Stable continuous interaction without unbounded queue growth

## 5. Natural interaction

- Avoid treating every agent event as a reason to speak.
- Conversational engine determines whether to acknowledge, summarize, defer, or silently incorporate task updates.
- No artificial filler; support unrelated conversation while background work proceeds; surface results at a natural moment.

## 6. Independent validation

- Deterministic acceptance tests, held-out demonstration fixtures, unmodified baseline comparisons, and explicit documentation of any deviations.
- Never replace real implementations with mocks or conceal failed experiments.

## 7. Revised implementation order

1. Environment inspection and bounded research.
2. Minimal text-based vertical slice.
3. Streaming speech integration and interruption handling.
4. Complete asynchronous voice-agent demonstration.
5. Validation, security testing and performance measurements.
6. Time-boxed native full-duplex experiments.
7. Reproducible delivery and compute proposal.
