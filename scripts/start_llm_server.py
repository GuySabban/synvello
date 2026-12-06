#!/usr/bin/env python3
"""Launch the separate-process OpenAI-compatible local LLM server (llama-cpp-python on CUDA)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_REPO = os.getenv("SYNVELLO_GGUF_REPO", "bartowski/Qwen2.5-7B-Instruct-GGUF")
DEFAULT_FILE = os.getenv("SYNVELLO_GGUF_FILE", "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
DEFAULT_ALIAS = os.getenv("SYNVELLO_LLM_MODEL", "qwen2.5-7b-instruct")


def ensure_model(repo_id: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_candidate = cache_dir / filename
    if local_candidate.exists() and local_candidate.stat().st_size > 0:
        return local_candidate
    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(cache_dir))
    return Path(path)


def _cuda_env() -> dict[str, str]:
    env = os.environ.copy()
    venv_root = Path(sys.prefix)
    lib_dirs = [str(p) for p in venv_root.glob("lib/python*/site-packages/nvidia/*/lib") if p.is_dir()]
    if lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Synvello local OpenAI-compatible LLM server.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--file", default=DEFAULT_FILE)
    parser.add_argument("--model-alias", default=DEFAULT_ALIAS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "synvello" / "models")
    args = parser.parse_args()

    model_path = ensure_model(args.repo, args.file, args.cache_dir)
    cmd = [
        sys.executable,
        "-m",
        "llama_cpp.server",
        "--model",
        str(model_path),
        "--model_alias",
        args.model_alias,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--n_ctx",
        str(args.n_ctx),
        "--n_gpu_layers",
        str(args.n_gpu_layers),
        "--chat_format",
        "chatml",
    ]
    print(f"Launching llama_cpp.server on http://{args.host}:{args.port}/v1 with {model_path.name}", flush=True)
    raise SystemExit(subprocess.call(cmd, env=_cuda_env()))


if __name__ == "__main__":
    main()
