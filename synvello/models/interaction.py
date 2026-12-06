"""Model-independent InteractionEngine interface (assignment §6).

Designed so the cascaded speech/text engine can later be replaced by a native
full-duplex engine (e.g. Moshi / MoshiRAG) without rewriting SynvelloRuntime.
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from typing import Any

from synvello.events.types import CapabilityFlags


class InteractionEngine(abc.ABC):
    """Abstract interface for conversational interaction engines."""

    @abc.abstractmethod
    def capabilities(self) -> CapabilityFlags:
        """Return explicit capability flags (never claim unsupported capabilities)."""

    @abc.abstractmethod
    async def start_session(self, session_id: str, persona: str) -> None:
        """Initialize engine state for a session."""

    @abc.abstractmethod
    async def stop_session(self, session_id: str) -> None:
        """Tear down session state and release resources."""

    @abc.abstractmethod
    async def deliver_external_context(
        self,
        session_id: str,
        context_summary: str,
        *,
        task_id: str | None = None,
        task_revision: int | None = None,
    ) -> None:
        """Inject concise external task status or finding into the conversational context."""

    @abc.abstractmethod
    async def generate_response_stream(
        self,
        session_id: str,
        user_text: str,
        *,
        generation_id: int,
        task_context: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Stream conversational text deltas for the given generation_id."""
        yield ""  # pragma: no cover

    @abc.abstractmethod
    async def interrupt_output(self, session_id: str, generation_id: int) -> None:
        """Cancel any active generation/TTS for the specified generation_id."""

    @abc.abstractmethod
    async def health(self) -> dict[str, Any]:
        """Report engine health, model status, and performance telemetry."""
