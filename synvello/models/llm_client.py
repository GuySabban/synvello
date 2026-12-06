"""OpenAI-compatible async HTTP LLM client with streaming and cancellation support.

Used independently by foreground conversational sessions and background agent sessions
(never sharing conversation state or raw tool traces).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from synvello.config import LLMProviderConfig


class LLMClientError(RuntimeError):
    """Raised when an inference server request fails."""


class OpenAICompatibleLLMClient:
    """Async streaming client for local (llama-server / vLLM) or remote OpenAI-compatible APIs."""

    def __init__(self, config: LLMProviderConfig) -> None:
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            timeout=httpx.Timeout(config.timeout_s, connect=10.0),
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def health_check(self) -> dict[str, Any]:
        """Check if the separate-process model server is reachable."""
        try:
            resp = await self._client.get("/models", timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("id") for m in data.get("data", [])] if isinstance(data, dict) else []
                return {"ok": True, "base_url": self.config.base_url, "models": models}
            return {"ok": False, "base_url": self.config.base_url, "status": resp.status_code}
        except Exception as exc:
            return {"ok": False, "base_url": self.config.base_url, "error": str(exc)}

    async def chat_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Non-streaming chat completion (used by background agent steps)."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": self.config.temperature if temperature is None else temperature,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop
        try:
            resp = await self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"] or "")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise LLMClientError(f"LLM completion failed ({self.config.base_url}): {exc}") from exc

    async def stream_chat_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """Stream token deltas from an OpenAI-compatible server; aborts cleanly on cancel_event."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": self.config.temperature if temperature is None else temperature,
            "stream": True,
        }
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                        delta = chunk["choices"][0].get("delta", {}).get("content")
                        if delta:
                            yield str(delta)
                    except (KeyError, IndexError, json.JSONDecodeError):
                        continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise LLMClientError(f"LLM stream failed ({self.config.base_url}): {exc}") from exc
