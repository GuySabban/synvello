"""Configuration for Synvello runtime, model servers, and workspace permissions."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_nonempty(*keys: str, default: str) -> str:
    for key in keys:
        val = os.getenv(key)
        if val is not None and val.strip():
            return val.strip()
    return default


def _default_background_llm() -> LLMProviderConfig:
    fg_url = _env_nonempty("SYNVELLO_LLM_BASE_URL", default="http://127.0.0.1:8765/v1")
    bg_url = _env_nonempty(
        "SYNVELLO_BG_LLM_BASE_URL",
        "REASONING_API_BASE",
        default="http://127.0.0.1:8766/v1",
    )
    if bg_url == fg_url:
        bg_key = _env_nonempty("REASONING_API_KEY", "SYNVELLO_LLM_API_KEY", default="local-no-key")
    else:
        bg_key = _env_nonempty("REASONING_API_KEY", default="local-no-key")
    return LLMProviderConfig(
        base_url=bg_url,
        model=_env_nonempty("REASONING_MODEL", "SYNVELLO_LLM_MODEL", default="qwen2.5-7b-instruct"),
        api_key=bg_key,
        max_tokens=768,
        temperature=0.1,
    )


@dataclass
class LLMProviderConfig:
    """OpenAI-compatible HTTP inference endpoint configuration."""

    base_url: str
    model: str
    api_key: str = "local-no-key"
    timeout_s: float = 60.0
    max_tokens: int = 512
    temperature: float = 0.3


@dataclass
class SynvelloConfig:
    """Top-level configuration loaded from environment variables."""

    workspace_root: Path = field(
        default_factory=lambda: Path(
            os.getenv("SYNVELLO_WORKSPACE_ROOT", "./examples/fixtures")
        ).resolve()
    )
    db_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SYNVELLO_DB_PATH", "./runs/synvello.db")
        ).resolve()
    )
    host: str = field(default_factory=lambda: os.getenv("SYNVELLO_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("SYNVELLO_PORT", "8080")))
    auth_token: str = field(
        default_factory=lambda: os.getenv("SYNVELLO_AUTH_TOKEN", "").strip()
        or secrets.token_urlsafe(32)
    )
    allowed_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv("SYNVELLO_ALLOWED_ORIGINS", "").split(",")
            if o.strip()
        ]
    )
    allow_command_execution: bool = field(
        default_factory=lambda: os.getenv("SYNVELLO_ALLOW_COMMAND_EXECUTION", "0") == "1"
    )

    # Separate-process model server URLs (foreground and background logically independent)
    foreground_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(
            base_url=_env_nonempty("SYNVELLO_LLM_BASE_URL", default="http://127.0.0.1:8765/v1"),
            model=_env_nonempty("SYNVELLO_LLM_MODEL", default="qwen2.5-7b-instruct"),
            api_key=_env_nonempty("SYNVELLO_LLM_API_KEY", default="local-no-key"),
            max_tokens=256,
            temperature=0.5,
        )
    )
    background_llm: LLMProviderConfig = field(default_factory=_default_background_llm)

    # Speech pipeline settings (cascaded approximation)
    speech_enabled: bool = field(
        default_factory=lambda: os.getenv("SYNVELLO_SPEECH_ENABLED", "1") == "1"
    )
    stt_model: str = field(default_factory=lambda: os.getenv("SYNVELLO_STT_MODEL", "base.en"))
    stt_device: str = field(default_factory=lambda: os.getenv("SYNVELLO_STT_DEVICE", "cuda"))
    stt_compute_type: str = field(
        default_factory=lambda: os.getenv("SYNVELLO_STT_COMPUTE_TYPE", "float16")
    )
    tts_voice: str = field(
        default_factory=lambda: os.getenv("SYNVELLO_TTS_VOICE", "en_US-lessac-medium")
    )

    # Runtime bounds
    max_concurrent_tasks: int = 4
    event_queue_size: int = 256
    task_timeout_s: float = 120.0
    max_agent_steps: int = 12
    persona: str = field(
        default_factory=lambda: os.getenv(
            "SYNVELLO_PERSONA",
            "Concise, natural, grounded engineering partner. No filler, no repetitive acknowledgments.",
        )
    )
