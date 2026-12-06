"""Abstract interface for background reasoning and execution agents."""

from __future__ import annotations

import abc
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from synvello.events.types import TaskFinding, TaskRecord


@dataclass
class AgentRunResult:
    """Outcome produced by an AgentBackend for a specific task revision."""

    task_id: str
    revision: int
    summary: str
    findings: list[TaskFinding] = field(default_factory=list)
    tool_calls_executed: int = 0
    tool_calls_denied: int = 0
    prompt_injections_flagged: int = 0


ProgressCallback = Callable[[str, TaskFinding | None], Awaitable[None]]


class AgentBackend(abc.ABC):
    """Background reasoning & execution engine (assignment §6.C)."""

    label: str = "abstract"

    @abc.abstractmethod
    async def run_task(
        self,
        task: TaskRecord,
        *,
        expected_revision: int,
        cancel_event: asyncio.Event,
        on_progress: ProgressCallback,
    ) -> AgentRunResult:
        """Execute a background task until completion, cancellation, or revision change."""
