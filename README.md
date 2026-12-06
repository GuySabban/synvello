# Synvello

**Intelligence without turns.**

Synvello is an open-source, real-time voice interface for AI agents. You talk to it continuously; it hands longer jobs to background agents and keeps the conversation going while they run. You can interrupt, add constraints ("don't modify anything"), ask what it's doing, or cancel, and results come back into the conversation when they're ready.

It is inspired by Thinking Machines Lab's [interaction models](https://thinkingmachines.ai/blog/interaction-models/). Synvello does not reproduce their model; it approximates the experience with available open models and original systems engineering.

## Status

**Pre-prototype. Nothing runs yet.** This repository currently holds the engineering assignment and project docs. Code lands here as it is built and tested.

| Area | Status |
| --- | --- |
| Cascaded speech path (speech-to-text → LLM → text-to-speech) | Not started |
| Background task runtime (delegate, steer, cancel, deliver) | Not started |
| Permission-scoped agent tools | Not started |
| Browser interface | Not started |
| Native full-duplex experiments (Moshi, PersonaPlex, MoshiRAG) | Not started |

Every capability will be reported as PASS, FAIL or NOT SUPPORTED with evidence. See [docs/progress.md](docs/progress.md).

## Plan

1. **Cascaded prototype first.** Streaming speech-to-text, an LLM and streaming text-to-speech, with interruption. Clearly labelled as a cascaded approximation, not native full-duplex speech.
2. **Asynchronous agent runtime.** Typed task lifecycle, revision numbers so stale results never override newer instructions, permissions enforced outside the model.
3. **Time-boxed native full-duplex experiments** on the current GPU (NVIDIA T4), with measured results.
4. **Native full-duplex interaction** as the long-term goal, on stronger hardware.

The full assignment is in [docs/assignment.md](docs/assignment.md). Decisions are recorded in [docs/decisions/](docs/decisions/).

## License

Synvello's own code is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)). Model weights, checkpoints and third-party components keep their own licenses, which are documented as they are added. Model weights are never committed to this repository.
