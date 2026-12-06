# Synvello Hardware & Performance Benchmarks

## 1. Verified Environment Baseline

Recorded directly on the development machine on 2026-12-06 (machine-readable baseline: `benchmarks/results/environment.json`).

| Field | Verified Value |
| --- | --- |
| Machine / Provider | Devin Cloud VM (AWS KVM) |
| Operating System | Ubuntu 22.04.5 LTS (`6.8.0-1060-aws` x86_64) |
| CPU | Intel Xeon Platinum 8259CL @ 2.50 GHz (8 vCPU, AVX-512) |
| System RAM | 31 GiB (29 GiB available at baseline) |
| Disk | 124 GB root volume (113 GB available at baseline) |
| GPU | NVIDIA Tesla T4 (TU104GL), 15,360 MiB VRAM, Turing architecture, compute capability 7.5 |
| GPU Driver | `nvidia-driver-580-server` (`580.196.07`), CUDA Driver API 13.0 |
| PyTorch / CUDA | `torch 2.6.0+cu124`, `torchaudio 2.6.0+cu124`; `torch.cuda.is_available() == True`; FP16 matmul verified |
| BF16 Note | Turing (sm_75) has **no hardware native BF16 Tensor Cores** (PyTorch reports `is_bf16_supported() == True` via software emulation; FP16/INT8/INT4 are native fast paths) |
| Python | 3.10.12 (`.venv`) |
| Rust / Cargo | Installed (`~/.cargo/bin/rustc`, `~/.cargo/bin/cargo`) |
| Docker | Installed (`/usr/bin/docker`) |
| FFmpeg | Installed (`/usr/bin/ffmpeg`) |
| Display / Browser | Virtual X display (`DISPLAY=:0`), Google Chrome for Testing `156.0.8078.47` |
| Audio Hardware | No physical microphone/speakers (`aplay`/`arecord` absent); tests use reproducible recorded/synthesized WAV fixtures and browser Web Audio API |
| Network | Outbound HTTPS to `github.com`, `huggingface.co`, `pypi.org` verified (HTTP 200) |
| Credentials | Local ungated models only (`HF_TOKEN` unset, no paid reasoning API configured) |

## 2. Speech Pipeline & Runtime Benchmarks

*Populated in Phase 3 & Phase 6 after speech models and LLM server are running.*

## 3. Native Full-Duplex Spike (Phase 7)

*Populated in Phase 7 after time-boxed Moshi T4 experiments.*
