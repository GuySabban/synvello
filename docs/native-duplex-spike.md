# Native Full-Duplex Spike (Phase 7 — Time-Boxed Evaluation)

Date: 2026-12-06  
Hardware: NVIDIA Tesla T4 (`sm_75`, `15,360 MiB` total / `14.56 GiB` PyTorch usable VRAM)

## Objective

Determine whether a native full-duplex speech model (**Moshi / MoshiRAG** or **PersonaPlex**) can run directly on the current Tesla T4 alongside Synvello's asynchronous runtime, and document the exact integration boundary for `InteractionEngine`.

## Verified Hardware & Hugging Face Probes

| Model / Repo | HF Gated? | Weight Format / Footprint | Feasibility on Current T4 (14.56 GiB usable) |
|---|---|---|---|
| `kyutai/moshiko-pytorch-bf16` | No (`gated=false`, 5 files) | BF16 (~15.4 GB estimate) | **NOT SUPPORTED** — exceeds 14.56 GiB usable VRAM; T4 (`sm_75`) also lacks native BF16 Tensor Cores (emulated FP32/FP16). |
| `kyutai/moshiko-pytorch-q8` | No (`gated=false`, 6 files) | 8-bit quantized (~8–9 GB VRAM estimate) | **PARTIAL / SOLO ONLY** — fits solo on T4 if the background reasoning LLM is offloaded to a remote endpoint or second GPU, but cannot co-reside with a local 7B background LLM (~4.8 GiB) + KV cache + audio codec without OOM risk. |
| `nvidia/personaplex-7b-v1` | **Yes** (`gated="auto"`, NVIDIA Open Model License) | BF16 (~15+ GB VRAM estimate) | **NOT SUPPORTED** — requires owner `HF_TOKEN` + license acceptance, plus >16 GiB VRAM for BF16 without CPU offload. |

## Architectural Integration Findings (MoshiRAG vs Cascaded Engine)

Synvello's `InteractionEngine` abstract interface (`synvello/models/interaction.py`) isolates the runtime from whether the foreground engine is cascaded (`CascadedInteractionEngine`) or native full-duplex (`MoshiRAGInteractionEngine` in a future phase):

1. **Capability Advertising**:
   - Current cascaded engine reports `native_full_duplex_speech=False`, `simulated_cascaded_duplex=True`, `native_context_injection=False`, `session_context_update=True`.
   - A future MoshiRAG adapter would report `native_full_duplex_speech=True`, `native_context_injection=True`.
2. **Pending-Conditioning vs Consumed-KV-Cache Cancellation** (critical distinction):
   - In upstream `MoshiRAG` (`moshi/moshi/models/lm.py`), external text embeddings are added via `streaming_sum` before entering the temporal transformer.
   - Clearing pending `streaming_sum` tensors **before** they are consumed prevents stale background results from entering the model.
   - **However**, once a conditioning tensor has been consumed into the rolling temporal-transformer KV cache, clearing the pending buffer **cannot undo** information already absorbed into the KV cache. Undoing already-consumed context requires either KV-cache truncation/rollback, explicit corrective conditioning ("Disregard the previous status; task X was cancelled"), or session reset.
   - Synvello's revision gating (`TaskRecord.revision` + `deliver_result` revision check) ensures superseded results are rejected **before** conditioning injection whenever possible.

## Recommendation

Keep the validated **cascaded approximation** (`Faster-Whisper` CUDA FP16 + dual-process `Qwen2.5-7B-Instruct-Q4_K_M` + `Piper` streaming TTS) as the default on T4 (16 GB), and target an **L4 (24 GB)** or **L40S (48 GB)** GPU (see `docs/compute-proposal.md`) for Phase 2 native full-duplex MoshiRAG/PersonaPlex integration.
