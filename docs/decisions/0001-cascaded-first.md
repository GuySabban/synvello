# 0001: Cascaded prototype first, native full-duplex as a time-boxed experiment

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

The preferred design is a native full-duplex speech model with asynchronous context injection, such as Kyutai's MoshiRAG. The development GPU is an NVIDIA T4 (16 GB, compute capability 7.5, no native BF16).

Documented upstream, not yet verified on this hardware:

- MoshiRAG checkpoints are published in bf16.
- The MoshiRAG pipeline needs the Moshi front end, a streaming speech-recognition model, frozen ARC-Encoder components and a retrieval LLM; Kyutai recommends serving the retrieval LLM locally with vLLM and reports sensitivity to retrieval delays over about 3 seconds.
- MoshiRAG's retrieval is designed to finish within the short gap before a response's core content. Long-running agent tasks with status updates, steering and cancellation are a different regime, and better hardware does not remove that gap.

## Decision

1. Build a cascaded pipeline (streaming speech-to-text → LLM → streaming text-to-speech) first, and use it to deliver the target demonstration end to end.
2. Give native full-duplex models (Moshi, then PersonaPlex) a fixed time box on the T4, recording measurements whether they succeed or fail.
3. Keep the interaction engine behind a model-independent interface with explicit capability flags, so a native full-duplex engine can replace the cascaded one without rewriting the runtime.

## Consequences

- The first prototype is labelled everywhere as a cascaded approximation, not native full-duplex speech.
- Measured T4 limits feed `docs/compute-proposal.md` for stronger hardware.
- The long-task problem (results arriving long after the triggering question) stays an open research question for the native engine.
