"""Automated tests for SynvelloRuntime, task lifecycle, concurrency, barge-in, and §7 race conditions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from synvello.agents.base import AgentRunResult
from synvello.agents.deterministic import DeterministicAgentBackend
from synvello.agents.tools import ScopedToolExecutor
from synvello.config import SynvelloConfig
from synvello.core.runtime import SynvelloRuntime
from synvello.events.types import (
    CapabilityFlags,
    EventType,
    RuntimeEvent,
    TaskState,
)
from synvello.memory.store import MemoryStore
from synvello.models.interaction import InteractionEngine
from synvello.permissions.engine import PermissionEngine


class StubInteractionEngine(InteractionEngine):
    """Minimal deterministic InteractionEngine for runtime unit tests."""

    def __init__(self, chunk_delay_s: float = 0.02) -> None:
        self.chunk_delay_s = chunk_delay_s
        self.external_contexts: list[tuple[str, str, str | None, int | None]] = []
        self.interrupted_generations: list[int] = []
        self._cancel_events: dict[int, asyncio.Event] = {}

    def capabilities(self) -> CapabilityFlags:
        return CapabilityFlags(engine_name="stub-test-engine")

    async def start_session(self, session_id: str, persona: str) -> None:
        return None

    async def stop_session(self, session_id: str) -> None:
        return None

    async def deliver_external_context(
        self,
        session_id: str,
        context_summary: str,
        *,
        task_id: str | None = None,
        task_revision: int | None = None,
    ) -> None:
        self.external_contexts.append((session_id, context_summary, task_id, task_revision))

    async def generate_response_stream(
        self,
        session_id: str,
        user_text: str,
        *,
        generation_id: int,
        task_context: list[str] | None = None,
    ) -> AsyncIterator[str]:
        ev = asyncio.Event()
        self._cancel_events[generation_id] = ev
        words = ["Acknowledged", " ", "your", " ", "request", " ", "about", " ", user_text[:20]]
        for w in words:
            if ev.is_set():
                break
            await asyncio.sleep(self.chunk_delay_s)
            if ev.is_set():
                break
            yield w

    async def interrupt_output(self, session_id: str, generation_id: int) -> None:
        self.interrupted_generations.append(generation_id)
        if generation_id in self._cancel_events:
            self._cancel_events[generation_id].set()

    async def health(self) -> dict[str, Any]:
        return {"ok": True}


def _make_workspace(tmp_path: Path, name: str = "demo_proj") -> Path:
    proj = tmp_path / name
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "startup.log").write_text("ERROR: KeyError: 'DATABASE_URL'\n", encoding="utf-8")
    (proj / "config.json").write_text('{"port": 8080}\n', encoding="utf-8")
    return proj


@pytest.mark.asyncio
async def test_race_result_arrives_after_cancel(tmp_path: Path) -> None:
    """§7 Race: result arrives after cancel -> MUST be rejected and never enter conversation."""
    proj = _make_workspace(tmp_path)
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.1)
    engine = StubInteractionEngine()
    runtime = SynvelloRuntime(cfg, engine, agent, perms, MemoryStore(cfg.db_path))
    await runtime.start()

    events: list[RuntimeEvent] = []
    ctx = await runtime.create_session()
    runtime.subscribe(ctx.session_id, lambda e: _append(events, e))

    task = await runtime.delegate_task(session_id=ctx.session_id, goal="Check logs", workspace_path=proj)
    orig_rev = task.revision
    cancelled, ack_ms = await runtime.cancel_task(task.task_id)
    assert cancelled is True
    assert ack_ms < 200.0

    # Simulate late result arriving for the cancelled revision
    accepted = await runtime.deliver_result(
        task.task_id,
        orig_rev,
        AgentRunResult(task_id=task.task_id, revision=orig_rev, summary="STALE RESULT"),
    )
    assert accepted is False
    assert task.state == TaskState.CANCELLED
    assert task.result_summary is None
    assert len(engine.external_contexts) == 0
    await asyncio.sleep(0.05)
    assert any(e.type == EventType.TASK_STALE_REJECTED for e in events)
    await runtime.stop()


@pytest.mark.asyncio
async def test_race_steer_arrives_after_completion(tmp_path: Path) -> None:
    """§7 Race: steer arrives after completion -> cleanly rejected without mutating completed task."""
    proj = _make_workspace(tmp_path)
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.01)
    engine = StubInteractionEngine()
    runtime = SynvelloRuntime(cfg, engine, agent, perms)
    await runtime.start()

    ctx = await runtime.create_session()
    task = await runtime.delegate_task(session_id=ctx.session_id, goal="Check logs", workspace_path=proj)
    await _wait_for_state(task, TaskState.COMPLETED)

    ok, msg = await runtime.steer_task(task.task_id, "Actually check port instead", restart=True)
    assert ok is False
    assert "completed" in msg.lower()
    assert task.state == TaskState.COMPLETED
    await runtime.stop()


@pytest.mark.asyncio
async def test_race_two_steers_in_quick_succession(tmp_path: Path) -> None:
    """§7 Race: two steers arrive in quick succession -> only latest revision delivers."""
    proj = _make_workspace(tmp_path)
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.04)
    engine = StubInteractionEngine()
    runtime = SynvelloRuntime(cfg, engine, agent, perms)
    await runtime.start()

    ctx = await runtime.create_session()
    task = await runtime.delegate_task(session_id=ctx.session_id, goal="Initial goal", workspace_path=proj)
    await asyncio.sleep(0.02)

    ok1, _ = await runtime.steer_task(task.task_id, "Steer 1", restart=True)
    ok2, _ = await runtime.steer_task(task.task_id, "Steer 2", restart=True)
    assert ok1 is True and ok2 is True
    assert task.revision == 3

    await _wait_for_state(task, TaskState.COMPLETED, timeout=3.0)
    assert task.delivered_revision == 3
    assert len(engine.external_contexts) == 1
    assert engine.external_contexts[0][3] == 3
    await runtime.stop()


@pytest.mark.asyncio
async def test_race_cancel_during_delivery(tmp_path: Path) -> None:
    """§7 Race: cancel arrives concurrently with deliver_result -> serialized under task lock."""
    proj = _make_workspace(tmp_path)
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.2)
    engine = StubInteractionEngine()
    runtime = SynvelloRuntime(cfg, engine, agent, perms)
    await runtime.start()

    ctx = await runtime.create_session()
    task = await runtime.delegate_task(session_id=ctx.session_id, goal="Check logs", workspace_path=proj)
    rev = task.revision

    cancel_res, deliver_res = await asyncio.gather(
        runtime.cancel_task(task.task_id),
        runtime.deliver_result(
            task.task_id,
            rev,
            AgentRunResult(task_id=task.task_id, revision=rev, summary="Racing result"),
        ),
    )
    # Exactly one wins: either cancel won (deliver=False) or deliver won (cancel=False)
    assert (cancel_res[0] and not deliver_res) or (deliver_res and not cancel_res[0])
    assert task.state in {TaskState.CANCELLED, TaskState.COMPLETED}
    await runtime.stop()


@pytest.mark.asyncio
async def test_concurrent_tasks_no_cross_contamination(tmp_path: Path) -> None:
    """§7: Concurrent background tasks run in parallel without mixing workspaces or findings."""
    p1 = _make_workspace(tmp_path, "proj_alpha")
    p2 = _make_workspace(tmp_path, "proj_beta")
    (p1 / "startup.log").write_text("ALPHA_UNIQUE_ERROR\n", encoding="utf-8")
    (p2 / "startup.log").write_text("BETA_UNIQUE_ERROR\n", encoding="utf-8")

    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.02)
    engine = StubInteractionEngine()
    runtime = SynvelloRuntime(cfg, engine, agent, perms)
    await runtime.start()

    ctx = await runtime.create_session()
    t1 = await runtime.delegate_task(session_id=ctx.session_id, goal="Check alpha", workspace_path=p1)
    t2 = await runtime.delegate_task(session_id=ctx.session_id, goal="Check beta", workspace_path=p2)
    await asyncio.gather(_wait_for_state(t1, TaskState.COMPLETED), _wait_for_state(t2, TaskState.COMPLETED))

    assert "proj_alpha" in (t1.result_summary or "")
    assert "proj_beta" in (t2.result_summary or "")
    assert "proj_beta" not in (t1.result_summary or "")
    assert "proj_alpha" not in (t2.result_summary or "")
    await runtime.stop()


@pytest.mark.asyncio
async def test_barge_in_cancels_generation_but_preserves_background_task(tmp_path: Path) -> None:
    """v2.1 §3: Interrupting speech cancels active generation WITHOUT cancelling valid background tasks."""
    proj = _make_workspace(tmp_path)
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.05)
    engine = StubInteractionEngine(chunk_delay_s=0.05)
    runtime = SynvelloRuntime(cfg, engine, agent, perms)
    await runtime.start()

    ctx = await runtime.create_session()
    task = await runtime.delegate_task(session_id=ctx.session_id, goal="Inspect app", workspace_path=proj)
    gen_id = await runtime.handle_user_message(ctx.session_id, "Tell me a long story while checking")
    await asyncio.sleep(0.03)

    # User barges in
    await runtime.set_user_speaking(ctx.session_id, True)
    assert gen_id in engine.interrupted_generations
    assert ctx.active_generation_id is None
    assert not task.state.is_terminal  # Background task MUST still be alive!

    await runtime.set_user_speaking(ctx.session_id, False)
    await _wait_for_state(task, TaskState.COMPLETED, timeout=3.0)
    assert task.state == TaskState.COMPLETED
    await runtime.stop()


@pytest.mark.asyncio
async def test_backend_failure_recovery(tmp_path: Path) -> None:
    """§13.11: Backend failure marks task FAILED cleanly without crashing runtime."""
    proj = _make_workspace(tmp_path)
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "test.db")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    agent = DeterministicAgentBackend(tools, step_delay_s=0.01, fail_on_step=2)
    engine = StubInteractionEngine()
    runtime = SynvelloRuntime(cfg, engine, agent, perms)
    await runtime.start()

    ctx = await runtime.create_session()
    task = await runtime.delegate_task(session_id=ctx.session_id, goal="Inspect app", workspace_path=proj)
    await _wait_for_state(task, TaskState.FAILED)
    assert "Simulated deterministic backend failure" in (task.error or "")

    # Runtime still responds to new messages cleanly
    gen_id = await runtime.handle_user_message(ctx.session_id, "Are you still there?")
    assert gen_id >= 1
    await runtime.stop()


async def _append(lst: list[RuntimeEvent], ev: RuntimeEvent) -> None:
    lst.append(ev)


async def _wait_for_state(task: Any, target: TaskState, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if task.state == target:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Task {task.task_id} stayed in {task.state} (expected {target})")
