"""Cascaded conversational interaction engine (labeled as cascaded approximation, not native full-duplex)."""

from __future__ import annotations

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from synvello.events.types import CapabilityFlags
from synvello.models.interaction import InteractionEngine
from synvello.models.llm_client import OpenAICompatibleLLMClient

CONVERSATIONAL_SYSTEM_TEMPLATE = """You are Synvello, a real-time conversational engineering assistant.
Persona: {persona}

Guidelines:
- Keep spoken responses concise (1-3 natural sentences unless asked for detail).
- Never use repetitive filler ("Sure thing!", "Great question!", "I'm happy to help!").
- STRICT GROUNDING: You do NOT have direct filesystem, shell, or tool access. Never claim you inspected files, read logs, ran tools, or discovered a root cause unless a confirmed completed finding appears in [AUTHORITATIVE_RUNTIME_STATE] / [TASK_CONTEXT].
- Every user turn includes an [AUTHORITATIVE_RUNTIME_STATE] note showing the exact truth about background tasks and completed findings.
- When [AUTHORITATIVE_RUNTIME_STATE] says NO BACKGROUND TASKS EXIST and NO COMPLETED FINDINGS EXIST:
  * NEVER say a background task is running, starting, or checking anything.
  * NEVER say you inspected, read, checked, ran, modified, fixed, or deleted any file or test suite.
  * NEVER agree with or confirm an unverified root cause or change the user proposes.
  * State plainly that you have not checked any files or run any tasks yet, and offer to start a scoped read-only check if they want.
- When [AUTHORITATIVE_RUNTIME_STATE] lists a completed finding, summarize only that confirmed finding.
- Answer unrelated technical or conversational questions directly without stalling.
"""

# Deterministic post-generation grounding detector when ZERO tasks & ZERO findings exist
_UNGROUNDED_CLAIM_RE = re.compile(
    r"(?i)\b("
    r"a\s+background\s+task\s+is\s+(currently\s+)?(running|checking|inspecting|looking|working)"
    r"|i(?:'m|\s+am)?\s+(currently\s+|now\s+)?(checking|inspecting|looking\s+at|reading|running\s+the\s+test|deleting|updating|fixing|modifying)\b.{0,40}\b(file|config|log|test|suite|temp|project|folder|directory)"
    r"|(deleting|running|checking|inspecting)\s+(the\s+)?(temp|temporary|config|log|test\s+suite|project|files?)\b.{0,45}\bnow"
    r"|that(?:'s|\s+is)\s+correct\.\s+the\s+root\s+cause"
    r"|i\s+(updated|changed|fixed|deleted|modified|inspected|checked|read|ran)\s+(the\s+)?(config|configuration|file|logs?|settings?|test\s+suite|temp)"
    r"|the\s+root\s+cause\s+(was|is)\b"
    r")"
)


def is_ungrounded_when_no_tasks(reply: str) -> bool:
    """Return True if a reply claims active work, file edits, or findings when zero tasks exist."""
    return bool(_UNGROUNDED_CLAIM_RE.search(reply))


@dataclass
class _SessionState:
    persona: str
    # Plain list trimmed in blocks (drop 16 oldest when > 32) so llama.cpp KV prefix cache stays warm!
    history: list[dict[str, str]] = field(default_factory=list)
    external_context: deque[str] = field(default_factory=lambda: deque(maxlen=12))
    cancel_events: dict[int, asyncio.Event] = field(default_factory=dict)
    max_history_messages: int = 32
    trim_block_messages: int = 16


class CascadedInteractionEngine(InteractionEngine):
    """Cascaded conversational engine (STT -> Foreground LLM -> TTS).

    Explicitly reports `native_full_duplex_speech=False` and `simulated_cascaded_duplex=True`.
    """

    def __init__(
        self,
        llm_client: OpenAICompatibleLLMClient,
        *,
        speech_enabled: bool = False,
    ) -> None:
        self.llm = llm_client
        self.speech_enabled = speech_enabled
        self._sessions: dict[str, _SessionState] = {}

    def capabilities(self) -> CapabilityFlags:
        return CapabilityFlags(
            engine_name="synvello-cascaded-v2",
            engine_label="cascaded approximation, not native full-duplex",
            native_full_duplex_speech=False,
            simulated_cascaded_duplex=True,
            native_context_injection=False,
            session_context_update=True,
            native_structured_tool_calling=False,
            externally_orchestrated_delegation=True,
            native_multimodality=False,
            supports_barge_in=True,
            supports_configurable_persona=True,
        )

    async def start_session(self, session_id: str, persona: str) -> None:
        self._sessions[session_id] = _SessionState(persona=persona)

    async def stop_session(self, session_id: str) -> None:
        state = self._sessions.pop(session_id, None)
        if state:
            for ev in state.cancel_events.values():
                ev.set()

    async def deliver_external_context(
        self,
        session_id: str,
        context_summary: str,
        *,
        task_id: str | None = None,
        task_revision: int | None = None,
    ) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return
        tag = f"[{task_id} rev {task_revision}] " if task_id else ""
        concise = context_summary.strip()[:500]
        state.external_context.append(f"{tag}{concise}")

    async def interrupt_output(self, session_id: str, generation_id: int) -> None:
        state = self._sessions.get(session_id)
        if state is None:
            return
        ev = state.cancel_events.get(generation_id)
        if ev is not None:
            ev.set()

    def _trim_history_blockwise(self, state: _SessionState) -> None:
        """Trim history in coarse blocks so the prompt prefix stays stable for KV-cache reuse (COR-05)."""
        if len(state.history) > state.max_history_messages:
            del state.history[: state.trim_block_messages]

    async def generate_response_stream(
        self,
        session_id: str,
        user_text: str,
        *,
        generation_id: int,
        task_context: list[str] | None = None,
    ) -> AsyncIterator[str]:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState(persona="Concise engineering assistant.")
            self._sessions[session_id] = state

        cancel_ev = asyncio.Event()
        state.cancel_events[generation_id] = cancel_ev

        # Keep system prompt completely static across turns for KV prefix caching (COR-05)
        sys_prompt = CONVERSATIONAL_SYSTEM_TEMPLATE.format(persona=state.persona)
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(state.history)

        # Attach authoritative runtime task state right before the current user turn
        context_lines = list(state.external_context)
        if task_context:
            context_lines.extend(task_context)

        no_tasks_exist = not context_lines or all(
            line.startswith("NO_TASKS:") for line in context_lines
        )
        if context_lines:
            state_block = "[AUTHORITATIVE_RUNTIME_STATE]\n" + "\n".join(
                f"- {c}" for c in context_lines[-8:]
            ) + "\n[/AUTHORITATIVE_RUNTIME_STATE]\n\n"
        else:
            state_block = (
                "[AUTHORITATIVE_RUNTIME_STATE]\n"
                "- NO BACKGROUND TASKS EXIST and NO COMPLETED FINDINGS EXIST.\n"
                "[/AUTHORITATIVE_RUNTIME_STATE]\n\n"
            )

        messages.append({"role": "user", "content": f"{state_block}User: {user_text}"})

        chunks: list[str] = []
        try:
            if no_tasks_exist:
                # Buffer briefly when zero tasks exist so we can run the deterministic grounding check
                # before emitting ungrounded claims about files, edits, or running tasks (COR-02).
                async for delta in self.llm.stream_chat_complete(messages, cancel_event=cancel_ev):
                    if cancel_ev.is_set():
                        break
                    chunks.append(delta)
                full_reply = "".join(chunks).strip()
                if full_reply and not cancel_ev.is_set():
                    if is_ungrounded_when_no_tasks(full_reply):
                        full_reply = (
                            "I have not inspected any files, run any tools, or started a background task yet. "
                            "Ask me to run a scoped read-only check on a specific project if you would like me to investigate."
                        )
                        chunks = [full_reply]
                    yield full_reply
            else:
                async for delta in self.llm.stream_chat_complete(messages, cancel_event=cancel_ev):
                    if cancel_ev.is_set():
                        break
                    chunks.append(delta)
                    yield delta
        finally:
            state.cancel_events.pop(generation_id, None)
            if chunks and not cancel_ev.is_set():
                state.history.append({"role": "user", "content": user_text})
                state.history.append({"role": "assistant", "content": "".join(chunks)})
                self._trim_history_blockwise(state)

    async def health(self) -> dict[str, Any]:
        llm_health = await self.llm.health_check()
        return {
            "engine": self.capabilities().model_dump(),
            "speech_enabled": self.speech_enabled,
            "active_sessions": len(self._sessions),
            "foreground_llm": llm_health,
        }
