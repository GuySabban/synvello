"""Streaming Speech-to-Text backed by faster-whisper (CTranslate2)."""

from __future__ import annotations

import asyncio
import ctypes
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


@dataclass
class TranscriptionResult:
    text: str
    audio_duration_s: float
    inference_ms: float
    rtf: float
    device: str
    model_name: str
    mode: str = "buffered_utterance"  # or "windowed_incremental"


class FasterWhisperSTT:
    """Lazy-loaded faster-whisper STT engine with latency and RTF telemetry."""

    def __init__(
        self,
        model_name: str = "base.en",
        device: str = "cuda",
        compute_type: str = "float16",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None
        self._init_time_s: float | None = None
        self._lock = asyncio.Lock()

    def _preload_cuda_libs(self) -> None:
        venv_root = Path(sys.prefix)
        for pattern in ("libcublas.so.12", "libcublasLt.so.12", "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"):
            for path in venv_root.glob(f"lib/python*/site-packages/nvidia/*/lib/{pattern}"):
                try:
                    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    def _load_sync(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        try:
            if self.device == "cuda":
                self._preload_cuda_libs()
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception:
            # Explicit fallback to CPU int8 if CUDA CTranslate2 fails (e.g., missing cuDNN lib)
            self.device = "cpu"
            self.compute_type = "int8"
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
            )
        self._init_time_s = time.perf_counter() - t0

    async def warmup(self) -> float:
        async with self._lock:
            await asyncio.to_thread(self._load_sync)
            return self._init_time_s or 0.0

    def _transcribe_array_sync(self, audio: np.ndarray, sample_rate: int) -> TranscriptionResult:
        self._load_sync()
        if sample_rate != 16000 and audio.size > 0:
            import math

            from scipy.signal import resample_poly

            g = math.gcd(16000, sample_rate)
            audio = resample_poly(audio, 16000 // g, sample_rate // g).astype(np.float32)
            sample_rate = 16000

        duration_s = float(audio.size) / float(sample_rate) if audio.size else 0.0
        t0 = time.perf_counter()
        segments, _info = self._model.transcribe(
            audio,
            beam_size=1,
            language="en",
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed_s = time.perf_counter() - t0
        rtf = elapsed_s / duration_s if duration_s > 0 else 0.0
        return TranscriptionResult(
            text=text,
            audio_duration_s=round(duration_s, 3),
            inference_ms=round(elapsed_s * 1000.0, 2),
            rtf=round(rtf, 4),
            device=self.device,
            model_name=self.model_name,
        )

    async def transcribe_wav_bytes(self, wav_bytes: bytes) -> TranscriptionResult:
        data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        return await asyncio.to_thread(self._transcribe_array_sync, data, int(sr))

    async def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return await asyncio.to_thread(self._transcribe_array_sync, samples, sample_rate)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._model is not None,
            "model": self.model_name,
            "device": self.device,
            "compute_type": self.compute_type,
            "init_time_s": round(self._init_time_s, 3) if self._init_time_s is not None else None,
        }
