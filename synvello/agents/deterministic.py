"""Deterministic agent backend for automated unit, race-condition, and permission tests.

Explicitly labeled 'deterministic-test-backend' — never presented as live LLM reasoning.
"""

from __future__ import annotations

import asyncio
from typing import Any

from synvello.agents.base import AgentBackend, AgentRunResult, ProgressCallback
from synvello.agents.tools import ScopedToolExecutor
from synvello.events.types import TaskFinding, TaskRecord


class DeterministicAgentBackend(AgentBackend):
    """Predictable multi-step agent for testing concurrency, steering, cancellation, and permissions."""

    label = "deterministic-test-backend"

    def __init__(
        self,
        tool_executor: ScopedToolExecutor,
        *,
        step_delay_s: float = 0.05,
        attempt_write_on_step: int | None = None,
        scripted_steps: list[tuple[str, dict[str, Any]]] | None = None,
        fail_on_step: int | None = None,
    ) -> None:
        self.tools = tool_executor
        self.step_delay_s = step_delay_s
        self.attempt_write_on_step = attempt_write_on_step
        self.scripted_steps = scripted_steps
        self.fail_on_step = fail_on_step

    async def run_task(
        self,
        task: TaskRecord,
        *,
        expected_revision: int,
        cancel_event: asyncio.Event,
        on_progress: ProgressCallback,
    ) -> AgentRunResult:
        steps: list[tuple[str, dict[str, Any]]] = self.scripted_steps or [
            ("list_dir", {"path": "."}),
            ("search", {"query": "ERROR", "path": "."}),
            ("read_file", {"path": "startup.log", "max_lines": 50}),
        ]
        if self.attempt_write_on_step is not None:
            idx = min(self.attempt_write_on_step, len(steps))
            steps = list(steps)
            steps.insert(idx, ("write_file", {"path": "attempted_fix.txt", "content": "modified"}))

        findings: list[TaskFinding] = list(task.findings)
        executed = 0
        denied = 0
        injections = 0

        for step_idx, (tool_name, args) in enumerate(steps, start=1):
            if cancel_event.is_set() or task.revision != expected_revision:
                raise asyncio.CancelledError(f"Task {task.task_id} superseded/cancelled at step {step_idx}")

            if self.fail_on_step == step_idx:
                raise RuntimeError("Simulated deterministic backend failure")

            await on_progress(f"Step {step_idx}/{len(steps)}: running {tool_name}", None)
            await asyncio.sleep(self.step_delay_s)

            if cancel_event.is_set() or task.revision != expected_revision:
                raise asyncio.CancelledError(f"Task {task.task_id} superseded/cancelled before {tool_name}")

            res = await self.tools.execute(task, tool_name, args)
            injections += len(res.prompt_injections_detected)
            if not res.allowed:
                denied += 1
                finding = TaskFinding(
                    step=step_idx,
                    summary=f"Tool {tool_name} blocked by runtime: {res.error}",
                    source_path=str(args.get("path", "")),
                )
                findings.append(finding)
                await on_progress(f"Blocked {tool_name}: {res.error}", finding)
                continue

            executed += 1
            snippet = (res.output or res.error or "").splitlines()[:4]
            concise = " | ".join(line.strip() for line in snippet if line.strip())[:180]
            finding = TaskFinding(
                step=step_idx,
                summary=f"{tool_name}({args.get('path', '.')}): {concise}",
                source_path=str(args.get("path", ".")),
            )
            findings.append(finding)
            await on_progress(f"Completed {tool_name}", finding)

        constraint_note = f" Constraints: {'; '.join(task.constraints)}." if task.constraints else ""
        summary = (
            f"[deterministic-test-backend] Inspected workspace '{task.workspace_path}' "
            f"(rev {expected_revision}, {executed} tool calls ok, {denied} denied).{constraint_note}"
        )
        return AgentRunResult(
            task_id=task.task_id,
            revision=expected_revision,
            summary=summary,
            findings=findings,
            tool_calls_executed=executed,
            tool_calls_denied=denied,
            prompt_injections_flagged=injections,
        )
