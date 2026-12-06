"""Voice Activity Detection (VAD) for speech endpointing and low-latency barge-in."""

from __future__ import annotations

import numpy as np


class EnergyVAD:
    """Lightweight frame-level RMS VAD (<0.1 ms/frame) for streaming speech detection & barge-in."""

    def __init__(
        self,
        sample_rate: int = 16000,
        energy_threshold: float = 0.015,
        min_speech_ms: int = 120,
        min_silence_ms: int = 450,
    ) -> None:
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._in_speech = False

    def reset(self) -> None:
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._in_speech = False

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process_pcm16(self, pcm_bytes: bytes) -> tuple[bool, bool]:
        """Process a PCM16 mono chunk.

        Returns (speech_started_event, speech_ended_event).
        """
        if not pcm_bytes:
            return False, False
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        chunk_ms = (samples.size / self.sample_rate) * 1000.0

        started = False
        ended = False
        if rms >= self.energy_threshold:
            self._speech_ms += chunk_ms
            self._silence_ms = 0.0
            if not self._in_speech and self._speech_ms >= self.min_speech_ms:
                self._in_speech = True
                started = True
        else:
            if self._in_speech:
                self._silence_ms += chunk_ms
                if self._silence_ms >= self.min_silence_ms:
                    self._in_speech = False
                    self._speech_ms = 0.0
                    self._silence_ms = 0.0
                    ended = True
            else:
                self._speech_ms = max(0.0, self._speech_ms - chunk_ms)
        return started, ended
