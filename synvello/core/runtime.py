"""Synvello asynchronous runtime: conversation state, revision-aware invalidation, and agent orchestration."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synvello.agents.base import AgentBackend, AgentRunResult
from synvello.config import SynvelloConfig
from synvello.core.router import classify_intent, resolve_explicit_workspace
from synvello.events.types import (
    AuditEntry,
    EventType,
    PermissionMode,
    RuntimeEvent,
    TaskFinding,
    TaskPermissions,
    TaskRecord,
    TaskState,
)
from synvello.memory.store import MemoryStore
from synvello.models.interaction import InteractionEngine
from synvello.permissions.engine import PermissionEngine

EventSubscriber = Callable[[RuntimeEvent], Awaitable[None]]


@dataclass
class _RunningTaskHandle:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    worker: asyncio.Task[None] | None = None


@dataclass
class SessionContext:
    session_id: str
    persona: str
    conversation_epoch: int = 0
    generation_id: int = 0
    active_generation_id: int | None = None
    active_generation_task: asyncio.Task[None] | None = None
    user_speaking: bool = False
    assistant_speaking: bool = False
    pending_deliveries: list[tuple[str, int, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


class SynvelloRuntime:
    """Core asynchronous orchestration runtime (assignment §6.B, §7, v2.1 §2-§5)."""

    def __init__(
        self,
        config: SynvelloConfig,
        interaction_engine: InteractionEngine,
        agent_backend: AgentBackend,
        permission_engine: PermissionEngine,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self.config = config
        self.engine = interaction_engine
        self.agent_backend = agent_backend
        self.permissions = permission_engine
        self.memory = memory_store

        self._sessions: dict[str, SessionContext] = {}
        self._tasks: dict[str, TaskRecord] = {}
        self._task_handles: dict[str, _RunningTaskHandle] = {}
        self._task_semaphore = asyncio.Semaphore(config.max_concurrent_tasks)
        self._subscribers: dict[str, list[EventSubscriber]] = {}
        self._global_subscribers: list[EventSubscriber] = []
        self._control_queue: asyncio.Queue[RuntimeEvent] = asyncio.Queue()
        self._event_queue: asyncio.Queue[RuntimeEvent] = asyncio.Queue(
            maxsize=config.event_queue_size
        )
        self._queue_wakeup: asyncio.Event = asyncio.Event()
        self._max_stored_tasks: int = 200
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._metrics: dict[str, list[float]] = {
            "cancel_ack_ms": [],
            "delegation_ms": [],
            "result_to_context_ms": [],
            "interrupt_ack_ms": [],
        }

    async def start(self) -> None:
        if self.memory is not None:
            await self.memory.initialize()
            await self.memory.mark_interrupted_tasks()
            for task in await self.memory.load_tasks(limit=self._max_stored_tasks):
                self._tasks[task.task_id] = task
                self._task_handles[task.task_id] = _RunningTaskHandle()
        self._dispatcher_task = asyncio.create_task(self._dispatch_loop())

    async def stop(self) -> None:
        for sid in list(self._sessions):
            await self.emergency_stop(sid, reason="Runtime shutdown")
            await self.engine.stop_session(sid)
        self._sessions.clear()
        self._subscribers.clear()
        if self._dispatcher_task is not None:
            self._dispatcher_task.cancel()
            try:
                await self._dispatcher_task
            except asyncio.CancelledError:
                pass
            self._dispatcher_task = None
        if self.memory is not None:
            await self.memory.close()

    async def close_session(self, session_id: str, reason: str = "Session closed") -> None:
        """Stop all active work for a session and release its in-memory resources."""
        if session_id in self._sessions:
            await self.emergency_stop(session_id, reason=reason)
            await self.engine.stop_session(session_id)
            self._sessions.pop(session_id, None)
        self._subscribers.pop(session_id, None)

    def subscribe(self, session_id: str | None, callback: EventSubscriber) -> None:
        if session_id is None:
            self._global_subscribers.append(callback)
        else:
            self._subscribers.setdefault(session_id, []).append(callback)

    def unsubscribe(self, session_id: str | None, callback: EventSubscriber) -> None:
        if session_id is None:
            if callback in self._global_subscribers:
                self._global_subscribers.remove(callback)
        else:
            subs = self._subscribers.get(session_id, [])
            if callback in subs:
                subs.remove(callback)

    _LOSSY_EVENT_TYPES = frozenset(
        {
            EventType.ASSISTANT_TEXT_DELTA,
            EventType.ASSISTANT_AUDIO_CHUNK,
            EventType.DIAGNOSTICS,
        }
    )

    async def _emit(self, event: RuntimeEvent) -> None:
        if event.type in self._LOSSY_EVENT_TYPES:
            if self._event_queue.full():
                try:
                    self._event_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await self._event_queue.put(event)
        elif event.type == EventType.ASSISTANT_TEXT_DONE:
            # Keep ASSISTANT_TEXT_DONE on the same FIFO queue as ASSISTANT_TEXT_DELTA so
            # completion can never overtake queued text deltas, while never dropping it.
            if self._event_queue.full():
                try:
                    self._event_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await self._event_queue.put(event)
        else:
            # Control, lifecycle, permission, and error events are NEVER dropped
            await self._control_queue.put(event)
        self._queue_wakeup.set()
        # If dispatcher is not running (e.g. unit test without start()), deliver directly
        if self._dispatcher_task is None:
            if not self._control_queue.empty():
                await self._deliver_event(self._control_queue.get_nowait())
            elif not self._event_queue.empty():
                await self._deliver_event(self._event_queue.get_nowait())

    async def _dispatch_loop(self) -> None:
        while True:
            while not self._control_queue.empty() or not self._event_queue.empty():
                if not self._control_queue.empty():
                    event = self._control_queue.get_nowait()
                else:
                    event = self._event_queue.get_nowait()
                await self._deliver_event(event)
            self._queue_wakeup.clear()
            if self._control_queue.empty() and self._event_queue.empty():
                await self._queue_wakeup.wait()

    async def _deliver_event(self, event: RuntimeEvent) -> None:
        targets = list(self._global_subscribers) + list(self._subscribers.get(event.session_id, []))
        for cb in targets:
            try:
                await cb(event)
            except Exception:
                # Never allow one broken subscriber to stall the runtime
                continue

    def persist_audit_entry(self, entry: AuditEntry) -> None:
        if self.memory is not None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.memory.save_audit(entry))
            except RuntimeError:
                pass

    async def create_session(self, session_id: str | None = None, persona: str | None = None) -> SessionContext:
        sid = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        effective_persona = persona or self.config.persona
        ctx = SessionContext(session_id=sid, persona=effective_persona)
        self._sessions[sid] = ctx
        await self.engine.start_session(sid, effective_persona)
        if self.memory is not None:
            await self.memory.save_session(sid, effective_persona)
        await self._emit(
            RuntimeEvent(
                type=EventType.SESSION_STARTED,
                session_id=sid,
                conversation_epoch=ctx.conversation_epoch,
                payload={
                    "capabilities": self.engine.capabilities().model_dump(),
                    "persona": effective_persona,
                    "agent_backend": self.agent_backend.label,
                },
            )
        )
        return ctx

    def get_session(self, session_id: str) -> SessionContext:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id}")
        return self._sessions[session_id]

    def get_task(self, task_id: str) -> TaskRecord:
        if task_id not in self._tasks:
            raise KeyError(f"Unknown task: {task_id}")
        return self._tasks[task_id]

    def list_tasks(self, session_id: str | None = None) -> list[TaskRecord]:
        tasks = list(self._tasks.values())
        if session_id is not None:
            tasks = [t for t in tasks if t.session_id == session_id]
        return sorted(tasks, key=lambda t: t.created_at)

    def get_metrics(self) -> dict[str, Any]:
        return {
            "metrics_ms": dict(self._metrics),
            "active_sessions": len(self._sessions),
            "total_tasks": len(self._tasks),
            "running_tasks": sum(1 for t in self._tasks.values() if t.state == TaskState.RUNNING),
            "queue_size": self._event_queue.qsize(),
            "queue_capacity": self._event_queue.maxsize,
        }

    # --- Interruption & Conversation Epoch Management (v2.1 §3) ---

    async def set_user_speaking(self, session_id: str, speaking: bool) -> None:
        ctx = self.get_session(session_id)
        ctx.user_speaking = speaking
        if speaking:
            await self._emit(
                RuntimeEvent(
                    type=EventType.USER_SPEECH_START,
                    session_id=session_id,
                    conversation_epoch=ctx.conversation_epoch,
                )
            )
            await self.interrupt_generation(session_id, reason="user_barge_in")
        else:
            await self._flush_pending_deliveries(session_id)

    async def interrupt_generation(self, session_id: str, reason: str = "user_interrupt") -> int:
        """Invalidate superseded foreground generation without cancelling valid background tasks."""
        t0 = time.perf_counter()
        ctx = self.get_session(session_id)
        cancelled_gen = ctx.active_generation_id
        ctx.conversation_epoch += 1
        ctx.active_generation_id = None
        ctx.assistant_speaking = False

        if cancelled_gen is not None:
            await self.engine.interrupt_output(session_id, cancelled_gen)
        if ctx.active_generation_task is not None and not ctx.active_generation_task.done():
            ctx.active_generation_task.cancel()
            try:
                await ctx.active_generation_task
            except (asyncio.CancelledError, Exception):
                pass
        ctx.active_generation_task = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics["interrupt_ack_ms"].append(round(elapsed_ms, 3))

        await self._emit(
            RuntimeEvent(
                type=EventType.USER_INTERRUPT,
                session_id=session_id,
                conversation_epoch=ctx.conversation_epoch,
                generation_id=cancelled_gen,
                payload={"reason": reason, "interrupt_ack_ms": round(elapsed_ms, 3)},
            )
        )
        if cancelled_gen is not None:
            await self._emit(
                RuntimeEvent(
                    type=EventType.ASSISTANT_GENERATION_CANCELLED,
                    session_id=session_id,
                    conversation_epoch=ctx.conversation_epoch,
                    generation_id=cancelled_gen,
                    payload={"reason": reason},
                )
            )
        return ctx.conversation_epoch

    async def handle_user_message(
        self,
        session_id: str,
        text: str,
        *,
        workspace_hint: str | None = None,
    ) -> int:
        """Process a user utterance: route task control intents and stream foreground reply."""
        ctx = self.get_session(session_id)
        clean = text.strip()
        if not clean:
            return ctx.generation_id

        # Interrupt any in-progress foreground response (without cancelling background tasks)
        if ctx.active_generation_id is not None or ctx.assistant_speaking:
            await self.interrupt_generation(session_id, reason="new_user_turn")

        ctx.generation_id += 1
        gen_id = ctx.generation_id
        ctx.active_generation_id = gen_id
        epoch = ctx.conversation_epoch

        await self._emit(
            RuntimeEvent(
                type=EventType.USER_TRANSCRIPT,
                session_id=session_id,
                conversation_epoch=epoch,
                generation_id=gen_id,
                payload={"text": clean},
            )
        )
        if self.memory is not None:
            await self.memory.add_turn(session_id, "user", clean, epoch, gen_id)

        # Route explicit task control intents (delegation, read-only downgrade, status, cancel)
        task_context_notes = await self._route_task_intents(session_id, clean, workspace_hint=workspace_hint)

        # Launch foreground streaming generation as a cancellable task
        ctx.active_generation_task = asyncio.create_task(
            self._run_foreground_generation(session_id, clean, gen_id, epoch, task_context_notes)
        )
        return gen_id

    async def _run_foreground_generation(
        self,
        session_id: str,
        user_text: str,
        gen_id: int,
        epoch: int,
        task_context_notes: list[str],
    ) -> None:
        ctx = self.get_session(session_id)
        ctx.assistant_speaking = True
        await self._emit(
            RuntimeEvent(
                type=EventType.ASSISTANT_GENERATION_START,
                session_id=session_id,
                conversation_epoch=epoch,
                generation_id=gen_id,
            )
        )
        chunks: list[str] = []
        try:
            async for delta in self.engine.generate_response_stream(
                session_id,
                user_text,
                generation_id=gen_id,
                task_context=task_context_notes,
            ):
                if ctx.active_generation_id != gen_id or ctx.conversation_epoch != epoch:
                    return
                chunks.append(delta)
                await self._emit(
                    RuntimeEvent(
                        type=EventType.ASSISTANT_TEXT_DELTA,
                        session_id=session_id,
                        conversation_epoch=epoch,
                        generation_id=gen_id,
                        payload={"delta": delta},
                    )
                )
            full_text = "".join(chunks).strip()
            if ctx.active_generation_id == gen_id and ctx.conversation_epoch == epoch:
                if not full_text:
                    err_msg = "Empty foreground generation: LLM returned zero tokens."
                    await self._emit(
                        RuntimeEvent(
                            type=EventType.ERROR,
                            session_id=session_id,
                            conversation_epoch=epoch,
                            generation_id=gen_id,
                            payload={"source": "foreground_generation", "error": err_msg},
                        )
                    )
                    fallback = (
                        "I could not generate a reply because the foreground language model returned no tokens."
                    )
                    await self._emit(
                        RuntimeEvent(
                            type=EventType.ASSISTANT_TEXT_DELTA,
                            session_id=session_id,
                            conversation_epoch=epoch,
                            generation_id=gen_id,
                            payload={"delta": fallback},
                        )
                    )
                    full_text = fallback
                await self._emit(
                    RuntimeEvent(
                        type=EventType.ASSISTANT_TEXT_DONE,
                        session_id=session_id,
                        conversation_epoch=epoch,
                        generation_id=gen_id,
                        payload={"text": full_text},
                    )
                )
                if self.memory is not None and full_text:
                    await self.memory.add_turn(session_id, "assistant", full_text, epoch, gen_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit(
                RuntimeEvent(
                    type=EventType.ERROR,
                    session_id=session_id,
                    conversation_epoch=epoch,
                    generation_id=gen_id,
                    payload={"source": "foreground_generation", "error": str(exc)},
                )
            )
        finally:
            if ctx.active_generation_id == gen_id:
                ctx.active_generation_id = None
                ctx.assistant_speaking = False
            await self._flush_pending_deliveries(session_id)

    async def _route_task_intents(
        self,
        session_id: str,
        text: str,
        *,
        workspace_hint: str | None = None,
    ) -> list[str]:
        """Route natural user control commands via structured intent classifier."""
        notes: list[str] = []
        active_tasks = [
            t for t in self.list_tasks(session_id) if not t.state.is_terminal
        ]
        decision = classify_intent(
            text,
            active_tasks,
            self.config.workspace_root,
            workspace_hint=workspace_hint,
        )

        if decision.intent == "cancel" and decision.target_task_id:
            await self.cancel_task(decision.target_task_id, reason=f"User said: {text}")
            notes.append(f"Cancelled task {decision.target_task_id}.")
            return notes

        if decision.intent == "readonly" and decision.target_task_id:
            await self.steer_task(
                decision.target_task_id,
                instructions=text,
                downgrade_read_only=True,
                restart=False,
            )
            notes.append(
                f"Task {decision.target_task_id} downgraded to read_only by runtime before next tool call."
            )
            return notes

        if decision.intent == "status":
            for t in active_tasks:
                notes.append(
                    f"Active task {t.task_id} (rev {t.revision}, {t.state.value}, mode={t.permissions.mode.value}): {t.progress}"
                )
            return notes

        if decision.intent == "delegate":
            if decision.workspace_path is None:
                notes.append(
                    "NO_TASKS: Delegation requires an explicit project name or workspace selection; no task was started."
                )
                return notes
            task = await self.delegate_task(
                session_id=session_id,
                goal=text,
                workspace_path=decision.workspace_path,
                mode=PermissionMode.READ_ONLY,
            )
            notes.append(
                f"Started background task {task.task_id} on workspace '{task.workspace_path}' in read_only mode."
            )
            return notes

        # Provide concise authoritative awareness of any running/recently completed tasks
        recent_tasks = self.list_tasks(session_id)[-3:]
        for t in recent_tasks:
            if not t.state.is_terminal:
                notes.append(f"Background task {t.task_id} is {t.state.value}: {t.progress}")
            elif t.state == TaskState.COMPLETED and t.result_summary:
                notes.append(f"Completed task {t.task_id}: {t.result_summary}")
        if not notes:
            notes.append("NO_TASKS: No background tasks exist and no findings exist.")
        return notes

    def _resolve_default_workspace(self, text: str) -> str | None:
        return resolve_explicit_workspace(self.config.workspace_root, text)

    # --- Asynchronous Task Lifecycle Operations (assignment §7) ---

    async def delegate_task(
        self,
        *,
        session_id: str,
        goal: str,
        workspace_path: str | Path,
        mode: PermissionMode = PermissionMode.READ_ONLY,
        require_approval_for_write: bool = True,
        allow_write_file: bool = False,
        allow_run_command: bool = False,
    ) -> TaskRecord:
        t0 = time.perf_counter()
        ctx = self.get_session(session_id)

        # Validate workspace root containment before even creating task
        path_check = self.permissions.validate_workspace_path(
            workspace_path, disallow_global_root=True
        )
        if not path_check.allowed or path_check.resolved_path is None:
            self.permissions.audit_event(
                session_id=session_id,
                action="delegation.denied",
                allowed=False,
                reason=path_check.reason,
                target=str(workspace_path),
            )
            await self._emit(
                RuntimeEvent(
                    type=EventType.PERMISSION_DENIED,
                    session_id=session_id,
                    conversation_epoch=ctx.conversation_epoch,
                    payload={"target": str(workspace_path), "reason": path_check.reason},
                )
            )
            raise PermissionError(path_check.reason)

        allowed_tools = ["list_dir", "read_file", "search", "validate_syntax"]
        if mode == PermissionMode.READ_WRITE:
            if allow_write_file:
                allowed_tools.append("write_file")
            if allow_run_command:
                allowed_tools.append("run_command")

        perms = TaskPermissions(
            workspace_root=str(path_check.resolved_path),
            mode=mode,
            allowed_tools=allowed_tools,
            allow_write_file=allow_write_file and mode == PermissionMode.READ_WRITE,
            allow_run_command=allow_run_command and mode == PermissionMode.READ_WRITE,
        )

        task = TaskRecord(
            session_id=session_id,
            goal=goal,
            workspace_path=str(path_check.resolved_path),
            state=TaskState.CREATED,
            revision=1,
            created_epoch=ctx.conversation_epoch,
            permissions=perms,
            backend_label=self.agent_backend.label,
        )
        self._tasks[task.task_id] = task
        self._task_handles[task.task_id] = _RunningTaskHandle()
        self._evict_old_terminal_tasks()

        await self._emit(
            RuntimeEvent(
                type=EventType.TASK_CREATED,
                session_id=session_id,
                conversation_epoch=ctx.conversation_epoch,
                task_id=task.task_id,
                task_revision=task.revision,
                payload={"task": task.model_dump()},
            )
        )

        if mode == PermissionMode.READ_WRITE and require_approval_for_write:
            task.state = TaskState.AWAITING_APPROVAL
            task.progress = "Awaiting user approval for write/command permissions"
            task.updated_at = time.time()
            if self.memory is not None:
                await self.memory.upsert_task(task)
            await self._emit(
                RuntimeEvent(
                    type=EventType.TASK_APPROVAL_REQUIRED,
                    session_id=session_id,
                    conversation_epoch=ctx.conversation_epoch,
                    task_id=task.task_id,
                    task_revision=task.revision,
                    payload={"task": task.model_dump()},
                )
            )
        else:
            await self._enqueue_task(task)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics["delegation_ms"].append(round(elapsed_ms, 3))
        return task

    def _evict_old_terminal_tasks(self) -> None:
        """Keep in-memory task table bounded by evicting oldest terminal tasks."""
        if len(self._tasks) <= self._max_stored_tasks:
            return
        terminal = sorted(
            (t for t in self._tasks.values() if t.state.is_terminal),
            key=lambda t: t.updated_at,
        )
        excess = len(self._tasks) - self._max_stored_tasks
        for t in terminal[:excess]:
            self._tasks.pop(t.task_id, None)
            self._task_handles.pop(t.task_id, None)

    async def approve_task(self, task_id: str, *, expected_revision: int | None = None) -> TaskRecord:
        task = self.get_task(task_id)
        handle = self._task_handles[task_id]
        ctx = self._sessions.get(task.session_id)
        epoch = ctx.conversation_epoch if ctx else 0
        async with handle.lock:
            stale_reason: str | None = None
            if task.state != TaskState.AWAITING_APPROVAL:
                stale_reason = f"Stale approval rejected: task {task_id} is {task.state.value}, not awaiting_approval"
            elif task.permissions.mode == PermissionMode.READ_ONLY:
                stale_reason = f"Stale approval rejected: task {task_id} was downgraded to read_only"
            elif expected_revision is not None and task.revision != expected_revision:
                stale_reason = (
                    f"Stale approval rejected: task {task_id} is at revision {task.revision}, "
                    f"not {expected_revision}"
                )
            if stale_reason is not None:
                entry = self.permissions.audit_event(
                    session_id=task.session_id,
                    task_id=task.task_id,
                    task_revision=task.revision,
                    action="permission.approval_rejected",
                    tool_name=None,
                    target=task.permissions.workspace_root,
                    allowed=False,
                    reason=stale_reason,
                )
                await self._emit(
                    RuntimeEvent(
                        type=EventType.PERMISSION_DENIED,
                        session_id=task.session_id,
                        conversation_epoch=epoch,
                        task_id=task.task_id,
                        task_revision=task.revision,
                        payload={"reason": stale_reason, "audit": entry.model_dump()},
                    )
                )
                raise PermissionError(stale_reason)

            self.permissions.audit_event(
                session_id=task.session_id,
                task_id=task.task_id,
                task_revision=task.revision,
                action="permission.write_approved",
                tool_name=None,
                target=task.permissions.workspace_root,
                allowed=True,
                reason=f"Explicit approval granted for mode={task.permissions.mode.value}",
            )
            await self._enqueue_task(task)
        return task

    async def _enqueue_task(self, task: TaskRecord) -> None:
        task.state = TaskState.QUEUED
        task.progress = "Queued for background execution"
        task.updated_at = time.time()
        if self.memory is not None:
            await self.memory.upsert_task(task)
        handle = self._task_handles[task.task_id]
        handle.cancel_event = asyncio.Event()
        expected_rev = task.revision
        handle.worker = asyncio.create_task(
            self._run_task_worker(task.task_id, expected_rev, handle.cancel_event)
        )

    async def _run_task_worker(
        self,
        task_id: str,
        expected_revision: int,
        cancel_event: asyncio.Event,
    ) -> None:
        task = self._tasks[task_id]
        ctx = self._sessions.get(task.session_id)
        epoch = ctx.conversation_epoch if ctx else 0

        async def on_progress(message: str, finding: TaskFinding | None) -> None:
            if cancel_event.is_set() or task.revision != expected_revision or task.state.is_terminal:
                return
            task.progress = message
            if finding is not None:
                task.findings.append(finding)
            task.updated_at = time.time()
            if self.memory is not None:
                await self.memory.upsert_task(task)
            await self._emit(
                RuntimeEvent(
                    type=EventType.TASK_UPDATED,
                    session_id=task.session_id,
                    conversation_epoch=epoch,
                    task_id=task.task_id,
                    task_revision=expected_revision,
                    payload={"state": task.state.value, "progress": message},
                )
            )

        try:
            async with self._task_semaphore:
                if cancel_event.is_set() or task.revision != expected_revision:
                    return
                task.state = TaskState.RUNNING
                task.progress = "Inspecting workspace"
                task.updated_at = time.time()
                if self.memory is not None:
                    await self.memory.upsert_task(task)
                await self._emit(
                    RuntimeEvent(
                        type=EventType.TASK_UPDATED,
                        session_id=task.session_id,
                        conversation_epoch=epoch,
                        task_id=task.task_id,
                        task_revision=expected_revision,
                        payload={"state": task.state.value, "progress": task.progress},
                    )
                )

                result = await asyncio.wait_for(
                    self.agent_backend.run_task(
                        task,
                        expected_revision=expected_revision,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                    ),
                    timeout=self.config.task_timeout_s,
                )
            await self.deliver_result(task_id, expected_revision, result)
        except asyncio.CancelledError:
            return
        except asyncio.TimeoutError:
            await self._mark_task_failed(task_id, expected_revision, f"Timed out after {self.config.task_timeout_s}s")
        except Exception as exc:
            await self._mark_task_failed(task_id, expected_revision, str(exc))

    async def _mark_task_failed(self, task_id: str, expected_revision: int, error: str) -> None:
        task = self._tasks[task_id]
        handle = self._task_handles[task_id]
        async with handle.lock:
            if task.revision != expected_revision or task.state.is_terminal:
                return
            task.state = TaskState.FAILED
            task.error = error
            task.progress = f"Failed: {error}"
            task.updated_at = time.time()
            task.completed_at = task.updated_at
            if self.memory is not None:
                await self.memory.upsert_task(task)
        ctx = self._sessions.get(task.session_id)
        await self._emit(
            RuntimeEvent(
                type=EventType.TASK_FAILED,
                session_id=task.session_id,
                conversation_epoch=ctx.conversation_epoch if ctx else 0,
                task_id=task.task_id,
                task_revision=expected_revision,
                payload={"error": error, "task": task.model_dump()},
            )
        )

    async def steer_task(
        self,
        task_id: str,
        instructions: str,
        *,
        downgrade_read_only: bool = False,
        restart: bool = False,
    ) -> tuple[bool, str]:
        """Steer a running task with updated constraints or a revised goal.

        Returns (accepted, message). Explicitly rejects steers arriving after completion/cancellation.
        """
        task = self.get_task(task_id)
        handle = self._task_handles[task_id]
        ctx = self._sessions.get(task.session_id)
        epoch = ctx.conversation_epoch if ctx else 0

        async with handle.lock:
            if task.state.is_terminal or task.state == TaskState.CANCELLING:
                return False, f"Cannot steer task {task_id}: already {task.state.value}"

            prev_state = task.state
            task.state = TaskState.STEERING_REQUESTED
            task.constraints.append(instructions)
            task.updated_at = time.time()

            downgraded_from_pending = downgrade_read_only and prev_state == TaskState.AWAITING_APPROVAL
            if downgraded_from_pending:
                # Atomically invalidate the obsolete write approval by bumping revision
                task.revision += 1

            if downgrade_read_only:
                entry = self.permissions.downgrade_task_to_read_only(
                    task, reason=f"Steered read-only: {instructions}"
                )
                await self._emit(
                    RuntimeEvent(
                        type=EventType.PERMISSION_CHANGED,
                        session_id=task.session_id,
                        conversation_epoch=epoch,
                        task_id=task.task_id,
                        task_revision=task.revision,
                        payload={"mode": task.permissions.mode.value, "audit": entry.model_dump()},
                    )
                )

            if downgraded_from_pending:
                # Write approval is no longer needed; transition directly to queued read-only execution
                if restart:
                    task.goal = f"{task.goal} | Updated instruction: {instructions}"
                await self._enqueue_task(task)
                steer_mode = "downgraded_and_enqueued_read_only"
            elif restart:
                # Cancel-and-restart with incremented revision, carrying over findings
                task.revision += 1
                task.goal = f"{task.goal} | Updated instruction: {instructions}"
                handle.cancel_event.set()
                if handle.worker is not None and not handle.worker.done():
                    handle.worker.cancel()
                if prev_state == TaskState.AWAITING_APPROVAL and task.permissions.mode != PermissionMode.READ_ONLY:
                    task.state = TaskState.AWAITING_APPROVAL
                    task.progress = "Steered while awaiting explicit write approval"
                    if self.memory is not None:
                        await self.memory.upsert_task(task)
                    steer_mode = "updated_awaiting_approval"
                else:
                    await self._enqueue_task(task)
                    steer_mode = "cancel_and_restart"
            else:
                # Live constraint update without discarding in-flight work
                task.state = prev_state if prev_state != TaskState.CREATED else TaskState.RUNNING
                task.progress = f"Constraint applied: {instructions[:80]}"
                if self.memory is not None:
                    await self.memory.upsert_task(task)
                steer_mode = "live_constraint_update"

            await self._emit(
                RuntimeEvent(
                    type=EventType.TASK_STEERED,
                    session_id=task.session_id,
                    conversation_epoch=epoch,
                    task_id=task.task_id,
                    task_revision=task.revision,
                    payload={
                        "instructions": instructions,
                        "downgrade_read_only": downgrade_read_only,
                        "steer_mode": steer_mode,
                        "task": task.model_dump(),
                    },
                )
            )
            return True, f"Steered task {task_id} ({steer_mode}, rev {task.revision})"

    async def cancel_task(self, task_id: str, reason: str = "User cancelled") -> tuple[bool, float]:
        """Cancel a task immediately and bump revision so late results are rejected."""
        t0 = time.perf_counter()
        task = self.get_task(task_id)
        handle = self._task_handles[task_id]
        ctx = self._sessions.get(task.session_id)
        epoch = ctx.conversation_epoch if ctx else 0

        async with handle.lock:
            if task.state.is_terminal:
                return False, 0.0
            task.state = TaskState.CANCELLING
            task.revision += 1
            handle.cancel_event.set()
            if handle.worker is not None and not handle.worker.done():
                handle.worker.cancel()
            task.state = TaskState.CANCELLED
            task.progress = f"Cancelled: {reason}"
            task.updated_at = time.time()
            task.completed_at = task.updated_at
            if self.memory is not None:
                await self.memory.upsert_task(task)

        ack_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics["cancel_ack_ms"].append(round(ack_ms, 3))
        await self._emit(
            RuntimeEvent(
                type=EventType.TASK_CANCELLED,
                session_id=task.session_id,
                conversation_epoch=epoch,
                task_id=task.task_id,
                task_revision=task.revision,
                payload={"reason": reason, "cancel_ack_ms": round(ack_ms, 3)},
            )
        )
        return True, ack_ms

    async def deliver_result(
        self,
        task_id: str,
        revision: int,
        result: AgentRunResult,
    ) -> bool:
        """Revision-gated result delivery: stale or cancelled results can NEVER enter conversation."""
        t0 = time.perf_counter()
        task = self.get_task(task_id)
        handle = self._task_handles[task_id]
        ctx = self._sessions.get(task.session_id)
        epoch = ctx.conversation_epoch if ctx else 0

        async with handle.lock:
            if (
                task.state in {TaskState.CANCELLING, TaskState.CANCELLED}
                or task.state.is_terminal
                or task.delivered_revision == revision
                or revision != task.revision
            ):
                await self._emit(
                    RuntimeEvent(
                        type=EventType.TASK_STALE_REJECTED,
                        session_id=task.session_id,
                        conversation_epoch=epoch,
                        task_id=task.task_id,
                        task_revision=revision,
                        payload={
                            "current_revision": task.revision,
                            "current_state": task.state.value,
                            "reason": "Stale, duplicate, or cancelled task result rejected",
                        },
                    )
                )
                return False

            safe_summary = self.permissions.sanitize_task_summary_for_foreground(result.summary)
            task.state = TaskState.COMPLETED
            task.result_summary = safe_summary
            task.findings = result.findings
            task.delivered_revision = revision
            task.progress = "Completed"
            task.updated_at = time.time()
            task.completed_at = task.updated_at
            if self.memory is not None:
                await self.memory.upsert_task(task)

        # Deliver scrubbed & fenced concise summary into InteractionEngine context
        await self.engine.deliver_external_context(
            task.session_id,
            safe_summary,
            task_id=task.task_id,
            task_revision=revision,
        )
        ctx_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics["result_to_context_ms"].append(round(ctx_ms, 3))

        await self._emit(
            RuntimeEvent(
                type=EventType.TASK_COMPLETED,
                session_id=task.session_id,
                conversation_epoch=epoch,
                task_id=task.task_id,
                task_revision=revision,
                payload={
                    "summary": safe_summary,
                    "tool_calls_executed": result.tool_calls_executed,
                    "tool_calls_denied": result.tool_calls_denied,
                    "prompt_injections_flagged": result.prompt_injections_flagged,
                    "result_to_context_ms": round(ctx_ms, 3),
                    "task": task.model_dump(),
                },
            )
        )

        # Natural surfacing: if user or assistant is mid-speech, queue until natural boundary
        if ctx is not None and (ctx.user_speaking or ctx.assistant_speaking):
            ctx.pending_deliveries.append((task.task_id, revision, safe_summary))
        else:
            await self._emit_result_delivered(task.session_id, task.task_id, revision, safe_summary)
        return True

    async def _flush_pending_deliveries(self, session_id: str) -> None:
        ctx = self._sessions.get(session_id)
        if ctx is None or ctx.user_speaking or ctx.assistant_speaking:
            return
        while ctx.pending_deliveries:
            task_id, revision, summary = ctx.pending_deliveries.pop(0)
            task = self._tasks.get(task_id)
            if task is None or task.revision != revision or task.state == TaskState.CANCELLED:
                continue
            await self._emit_result_delivered(session_id, task_id, revision, summary)

    async def _emit_result_delivered(
        self,
        session_id: str,
        task_id: str,
        revision: int,
        summary: str,
    ) -> None:
        ctx = self._sessions.get(session_id)
        await self._emit(
            RuntimeEvent(
                type=EventType.TASK_RESULT_DELIVERED,
                session_id=session_id,
                conversation_epoch=ctx.conversation_epoch if ctx else 0,
                task_id=task_id,
                task_revision=revision,
                payload={"summary": summary},
            )
        )

    async def emergency_stop(self, session_id: str, reason: str = "User triggered emergency stop") -> None:
        """Immediately halt foreground output and cancel all background tasks for the session."""
        if session_id in self._sessions:
            await self.interrupt_generation(session_id, reason=reason)
            self._sessions[session_id].pending_deliveries.clear()
        for task in self.list_tasks(session_id):
            if not task.state.is_terminal:
                await self.cancel_task(task.task_id, reason=reason)
        ctx = self._sessions.get(session_id)
        await self._emit(
            RuntimeEvent(
                type=EventType.EMERGENCY_STOP,
                session_id=session_id,
                conversation_epoch=ctx.conversation_epoch if ctx else 0,
                payload={"reason": reason},
            )
        )
