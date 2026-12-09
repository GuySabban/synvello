"""Typed event, lifecycle, revision, and capability schemas for Synvello."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskState(str, Enum):
    """Typed background task lifecycle per assignment §7."""

    CREATED = "created"
    AWAITING_APPROVAL = "awaiting_approval"
    QUEUED = "queued"
    RUNNING = "running"
    STEERING_REQUESTED = "steering_requested"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in {
            TaskState.CANCELLED,
            TaskState.COMPLETED,
            TaskState.FAILED,
        }


class PermissionMode(str, Enum):
    """Workspace access mode enforced independently of the language model."""

    READ_ONLY = "read_only"
    READ_WRITE = "read_write"


class CapabilityFlags(BaseModel):
    """Explicit interaction-engine capabilities (assignment §6)."""

    engine_name: str
    engine_label: str = "cascaded approximation, not native full-duplex"
    native_full_duplex_speech: bool = False
    simulated_cascaded_duplex: bool = True
    native_context_injection: bool = False
    session_context_update: bool = True
    native_structured_tool_calling: bool = False
    externally_orchestrated_delegation: bool = True
    native_multimodality: bool = False
    supports_barge_in: bool = True
    supports_configurable_persona: bool = True


class RevisionContext(BaseModel):
    """End-to-end revision tracking (v2.1 §3)."""

    session_id: str
    conversation_epoch: int = 0
    generation_id: int = 0
    task_id: str | None = None
    task_revision: int | None = None


class TaskPermissions(BaseModel):
    """Per-task permissions enforced by PermissionEngine before every tool call."""

    workspace_root: str
    mode: PermissionMode = PermissionMode.READ_ONLY
    allowed_tools: list[str] = Field(
        default_factory=lambda: ["list_dir", "read_file", "search", "validate_syntax"]
    )
    allow_write_file: bool = False
    allow_run_command: bool = False
    command_allowlist: list[str] = Field(
        default_factory=lambda: ["ls", "cat", "head", "tail"]
    )

    def downgrade_to_read_only(self) -> None:
        self.mode = PermissionMode.READ_ONLY
        self.allow_write_file = False
        self.allow_run_command = False
        self.allowed_tools = [
            t
            for t in self.allowed_tools
            if t in {"list_dir", "read_file", "search", "validate_syntax"}
        ]
        if not self.allowed_tools:
            self.allowed_tools = ["list_dir", "read_file", "search", "validate_syntax"]


class TaskFinding(BaseModel):
    """Concise finding or intermediate note carried across steers/revisions."""

    step: int
    summary: str
    source_path: str | None = None
    timestamp: float = Field(default_factory=time.time)


class TaskRecord(BaseModel):
    """State of an asynchronous background agent task."""

    task_id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    session_id: str
    goal: str
    workspace_path: str
    state: TaskState = TaskState.CREATED
    revision: int = 1
    created_epoch: int = 0
    permissions: TaskPermissions
    constraints: list[str] = Field(default_factory=list)
    progress: str = "Created"
    findings: list[TaskFinding] = Field(default_factory=list)
    result_summary: str | None = None
    error: str | None = None
    delivered_revision: int | None = None
    steer_revision: int = 0
    applied_steer_revision: int = 0
    backend_label: str = "unknown"
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    completed_at: float | None = None


class AuditEntry(BaseModel):
    """Immutable audit log entry for every tool call, approval, denial, and permission change."""

    entry_id: str = Field(default_factory=lambda: f"aud-{uuid.uuid4().hex[:10]}")
    timestamp: float = Field(default_factory=time.time)
    session_id: str
    task_id: str | None = None
    task_revision: int | None = None
    action: str
    tool_name: str | None = None
    target: str | None = None
    allowed: bool
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = ""
    entry_hash: str = ""


class EventType(str, Enum):
    """Typed runtime and transport events."""

    SESSION_STARTED = "session.started"
    SESSION_STATUS = "session.status"
    USER_SPEECH_START = "user.speech_start"
    USER_TRANSCRIPT = "user.transcript"
    USER_INTERRUPT = "user.interrupt"
    ASSISTANT_GENERATION_START = "assistant.generation_start"
    ASSISTANT_TEXT_DELTA = "assistant.text_delta"
    ASSISTANT_TEXT_DONE = "assistant.text_done"
    ASSISTANT_AUDIO_CHUNK = "assistant.audio_chunk"
    ASSISTANT_GENERATION_CANCELLED = "assistant.generation_cancelled"
    TASK_CREATED = "task.created"
    TASK_APPROVAL_REQUIRED = "task.approval_required"
    TASK_UPDATED = "task.updated"
    TASK_STEERED = "task.steered"
    TASK_CANCELLED = "task.cancelled"
    TASK_COMPLETED = "task.completed"
    TASK_FAILED = "task.failed"
    TASK_RESULT_DELIVERED = "task.result_delivered"
    TASK_STALE_REJECTED = "task.stale_rejected"
    PERMISSION_CHANGED = "permission.changed"
    PERMISSION_DENIED = "permission.denied"
    EMERGENCY_STOP = "runtime.emergency_stop"
    DIAGNOSTICS = "runtime.diagnostics"
    ERROR = "runtime.error"


class RuntimeEvent(BaseModel):
    """Envelope for all events flowing through SynvelloRuntime and WebSockets."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    type: EventType
    timestamp: float = Field(default_factory=time.time)
    session_id: str
    conversation_epoch: int = 0
    generation_id: int | None = None
    task_id: str | None = None
    task_revision: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
