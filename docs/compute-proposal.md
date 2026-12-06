# Synvello Compute Proposal

> All pricing figures and unmeasured model VRAM footprints below are **estimates** as of 2026-12 and must be verified against live cloud provider quotes before provisioning. No paid resources have been purchased.

## Summary of Options

| Tier | GPU Hardware | Est. On-Demand Cost (estimate) | Supported Architecture | When to Choose |
|---|---|---:|---|---|
| **Tier 0 (Current)** | 1x NVIDIA Tesla T4 (16 GB, `sm_75`) | ~$0.35–$0.55 / hr (estimate) | **Cascaded duplex** (`Faster-Whisper` CUDA FP16 + dual `Qwen2.5-7B-Instruct` Q4_K_M + `Piper` TTS). Measured `12.5 / 15.4 GiB` VRAM, `82 ms` contended fg TTFT. | Validated today for development, CI, and cascaded demos. |
| **Tier 1 (Recommended Next)** | 1x NVIDIA L4 (24 GB, `sm_89`, native BF16/FP8) or A10G (24 GB, `sm_86`) | ~$0.80–$1.20 / hr (estimate) | **Native full-duplex Moshi / MoshiRAG Q8** (~9–11 GB VRAM estimate) + local 7B Q4 background agent (~5 GB) OR remote reasoning API. | Lowest-cost path to native full-duplex speech on a single GPU with native BF16 Tensor Cores. |
| **Tier 2 (Full BF16 + Heavy Local Agent)** | 1x NVIDIA L40S (48 GB, `sm_89`) or A100 80 GB | ~$1.80–$3.50 / hr (estimate) | **Unquantized BF16 MoshiRAG / PersonaPlex-7B** (~16–20 GB VRAM estimate) + co-resident 14B–32B local reasoning model (~10–20 GB estimate). | Research & evaluation of unquantized full-duplex speech + strong local coding agents with zero API spend. |
| **Tier 3 (Hybrid Local + Remote Reasoning)** | 1x T4 (16 GB) or L4 (24 GB) + Configurable Remote Reasoning API | GPU + capped API budget | Local foreground speech/conversation (Moshi Q8 or cascaded) + remote frontier reasoning model via `REASONING_API_BASE` / `REASONING_API_KEY`. | Best reasoning quality for complex multi-repo coding tasks once an API budget is authorized. |

## Recommendation

1. **Short-term (now)**: Continue using the **Tier 0 T4** with dual-process `Qwen2.5-7B-Instruct-Q4_K_M` (`:8765` fg, `:8766` bg) — already verified end-to-end with `82 ms` contended foreground TTFT.
2. **Next milestone (native full-duplex)**: Provision **Tier 1 (1x L4 24 GB)** so `kyutai/moshiko-pytorch-q8` / `MoshiRAG` can run with native BF16 Tensor Core support alongside a local background agent, and obtain owner `HF_TOKEN` approval if evaluating gated `nvidia/personaplex-7b-v1`.
