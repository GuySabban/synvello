# Synvello Compute Proposal

> All cloud pricing figures and unmeasured model VRAM footprints below are **estimates** as of 2026-12 and must be verified against live provider quotes before provisioning. No paid resources have been purchased.

## Verified Upstream Requirements vs. Estimates

- **Base Moshi (quantized Q8 vs. BF16)**: Kyutai publishes an official 8-bit quantized checkpoint for **base Moshi** (`kyutai/moshiko-pytorch-q8`) alongside the BF16 checkpoint (`kyutai/moshiko-pytorch-bf16`). Quantized base Moshi is estimated at ~9–11 GB VRAM (estimate), while unquantized BF16 base Moshi is estimated at ~15.4 GB VRAM (estimate) and requires native BF16 Tensor Core hardware (Ampere `sm_80` / Ada `sm_89` or newer) for real-time frame cadence.
- **MoshiRAG (distinct from base Moshi)**: **No supported upstream Q8 MoshiRAG checkpoint is verified to exist.** MoshiRAG adds retrieval/streaming conditioning on top of the BF16 Moshi architecture; unquantized BF16 MoshiRAG + retrieval/conditioning overhead is estimated at **~16–20 GB VRAM (estimate)** and requires native BF16 support. It cannot fit on a 16 GB T4 (`14.56 GiB` usable VRAM, `sm_75`).
- **PersonaPlex (`nvidia/personaplex-7b-v1`)**: Verified as HF-gated (`gated="auto"`, NVIDIA Open Model License); unquantized BF16 footprint is estimated at ~16–18 GB VRAM (estimate) and requires owner HF authentication before evaluation.

## Summary of Options

| Tier | GPU Hardware | Est. On-Demand Cost (estimate) | Supported Architecture | When to Choose |
|---|---|---:|---|---|
| **Tier 0 (Current)** | 1x NVIDIA Tesla T4 (16 GB, `sm_75`) | ~$0.35–$0.55 / hr (estimate) | **Cascaded duplex** (`Faster-Whisper` CUDA FP16 + dual `Qwen2.5-7B-Instruct` Q4_K_M + `Piper` TTS). Measured `10.6–12.5 / 15.4 GiB` VRAM, `82 ms` contended fg TTFT. | Validated today for development, CI, and cascaded demos. |
| **Tier 1 (Quantized Base Moshi or Solo BF16 MoshiRAG)** | 1x NVIDIA L4 (24 GB, `sm_89`, native BF16/FP8) or A10G (24 GB, `sm_86`) | ~$0.80–$1.20 / hr (estimate) | Either **quantized base Moshi (`moshiko-pytorch-q8`, ~9–11 GB est.)** + local 7B Q4 background agent (~5 GB est.), **OR** **unquantized BF16 MoshiRAG (~16–20 GB est.)** solo with a remote reasoning API. Cannot co-locate BF16 MoshiRAG + a local 7B+ agent comfortably in 24 GB. | Lowest-cost single-GPU tier with native BF16 Tensor Cores for base Moshi Q8 or solo BF16 MoshiRAG + remote reasoning. |
| **Tier 2 (Full BF16 MoshiRAG + Local Agent)** | 1x NVIDIA L40S (48 GB, `sm_89`) or A100 80 GB | ~$1.80–$3.50 / hr (estimate) | **Unquantized BF16 MoshiRAG / PersonaPlex-7B** (~16–20 GB VRAM estimate) + co-resident 14B–32B local reasoning model (~10–20 GB VRAM estimate). | Required for running unquantized BF16 MoshiRAG alongside a co-resident local background reasoning model with zero API spend. |
| **Tier 3 (Hybrid Local + Remote Reasoning)** | 1x T4 (16 GB) or L4 (24 GB) + Configurable Remote Reasoning API | GPU + capped API budget | Local foreground speech/conversation (cascaded on T4, or base Moshi Q8 / BF16 MoshiRAG on L4) + remote frontier reasoning model via `REASONING_API_BASE` / `REASONING_API_KEY`. | Best reasoning quality for complex multi-repo coding tasks once an API budget is authorized. |

## Recommendation

1. **Short-term (now)**: Continue using **Tier 0 (1x T4)** with dual-process `Qwen2.5-7B-Instruct-Q4_K_M` (`:8765` fg, `:8766` bg) — measured at `82.0 ms` contended foreground TTFT and validated across a 319.63 s browser session.
2. **Next milestone (native full-duplex)**:
   - Provision **Tier 1 (1x L4 24 GB)** if evaluating **quantized base Moshi (`kyutai/moshiko-pytorch-q8`) + local 7B Q4 agent**, or **unquantized BF16 MoshiRAG paired with a remote reasoning API**.
   - Provision **Tier 2 (1x L40S 48 GB or A100 80 GB)** if evaluating **unquantized BF16 MoshiRAG + a co-resident local reasoning model** without assuming an unverified MoshiRAG Q8 checkpoint exists.
   - Obtain owner `HF_TOKEN` approval before evaluating gated `nvidia/personaplex-7b-v1`.
