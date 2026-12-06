"""Streaming Text-to-Speech backed by Piper ONNX voices with sentence chunking & cancellation."""

from __future__ import annotations

import asyncio
import io
import re
import time
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

DEFAULT_PIPER_REPO = "rhasspy/piper-voices"
DEFAULT_VOICE_ONNX = "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
DEFAULT_VOICE_JSON = "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TTSChunk:
    wav_bytes: bytes
    text: str
    sample_rate: int
    audio_duration_s: float
    synthesis_ms: float
    rtf: float


class PiperStreamingTTS:
    """Fast local ONNX TTS with sentence-level streaming and generation cancellation."""

    def __init__(
        self,
        voice_name: str = "en_US-lessac-medium",
        cache_dir: Path | None = None,
    ) -> None:
        self.voice_name = voice_name
        self.cache_dir = cache_dir or Path.home() / ".cache" / "synvello" / "piper"
        self._voice: Any = None
        self._init_time_s: float | None = None
        self._sample_rate: int = 22050
        self._lock = asyncio.Lock()

    def _load_sync(self) -> None:
        if self._voice is not None:
            return
        from piper.voice import PiperVoice

        t0 = time.perf_counter()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = hf_hub_download(
            repo_id=DEFAULT_PIPER_REPO,
            filename=DEFAULT_VOICE_ONNX,
            local_dir=str(self.cache_dir),
        )
        hf_hub_download(
            repo_id=DEFAULT_PIPER_REPO,
            filename=DEFAULT_VOICE_JSON,
            local_dir=str(self.cache_dir),
        )
        self._voice = PiperVoice.load(onnx_path)
        self._sample_rate = int(self._voice.config.sample_rate)
        self._init_time_s = time.perf_counter() - t0

    async def warmup(self) -> float:
        async with self._lock:
            await asyncio.to_thread(self._load_sync)
            return self._init_time_s or 0.0

    def _synthesize_sync(self, text: str) -> TTSChunk:
        self._load_sync()
        clean = text.strip()
        t0 = time.perf_counter()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self._sample_rate)
            # piper-tts 1.9+ synthesize_wav / synthesize API compatibility
            if hasattr(self._voice, "synthesize_wav"):
                self._voice.synthesize_wav(clean, wf)
            else:
                pcm_parts = [chunk.audio_int16_bytes for chunk in self._voice.synthesize(clean)]
                wf.writeframes(b"".join(pcm_parts))
        elapsed_s = time.perf_counter() - t0
        wav_bytes = buf.getvalue()
        # 44-byte WAV header, 2 bytes/sample mono
        num_samples = max(0, (len(wav_bytes) - 44) // 2)
        duration_s = float(num_samples) / float(self._sample_rate) if self._sample_rate else 0.0
        rtf = elapsed_s / duration_s if duration_s > 0 else 0.0
        return TTSChunk(
            wav_bytes=wav_bytes,
            text=clean,
            sample_rate=self._sample_rate,
            audio_duration_s=round(duration_s, 3),
            synthesis_ms=round(elapsed_s * 1000.0, 2),
            rtf=round(rtf, 4),
        )

    async def synthesize_text(self, text: str) -> TTSChunk:
        return await asyncio.to_thread(self._synthesize_sync, text)

    async def stream_sentences(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TTSChunk]:
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
        for sent in sentences:
            if cancel_event is not None and cancel_event.is_set():
                break
            chunk = await self.synthesize_text(sent)
            if cancel_event is not None and cancel_event.is_set():
                break
            yield chunk

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._voice is not None,
            "voice": self.voice_name,
            "sample_rate": self._sample_rate,
            "init_time_s": round(self._init_time_s, 3) if self._init_time_s is not None else None,
        }
