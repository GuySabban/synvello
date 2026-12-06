"""Configuration for Synvello runtime, model servers, and workspace permissions."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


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

    # Separate-process model server URLs (foreground and background logically independent)
    foreground_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(
            base_url=os.getenv("SYNVELLO_LLM_BASE_URL", "http://127.0.0.1:8765/v1"),
            model=os.getenv("SYNVELLO_LLM_MODEL", "qwen2.5-7b-instruct"),
            api_key=os.getenv("SYNVELLO_LLM_API_KEY", "local-no-key"),
            max_tokens=256,
            temperature=0.5,
        )
    )
    background_llm: LLMProviderConfig = field(
        default_factory=lambda: LLMProviderConfig(
            base_url=os.getenv(
                "SYNVELLO_BG_LLM_BASE_URL",
                os.getenv(
                    "REASONING_API_BASE",
                    os.getenv("SYNVELLO_LLM_BASE_URL", "http://127.0.0.1:8765/v1"),
                ),
            ),
            model=os.getenv(
                "REASONING_MODEL",
                os.getenv("SYNVELLO_LLM_MODEL", "qwen2.5-7b-instruct"),
            ),
            api_key=os.getenv(
                "REASONING_API_KEY",
                os.getenv("SYNVELLO_LLM_API_KEY", "local-no-key"),
            ),
            max_tokens=768,
            temperature=0.1,
        )
    )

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
