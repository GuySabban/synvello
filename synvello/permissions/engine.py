"""Runtime-enforced permission engine, workspace scoping, secret scrubbing, and audit logging."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from synvello.events.types import (
    AuditEntry,
    PermissionMode,
    TaskPermissions,
    TaskRecord,
)

READ_TOOLS = frozenset({"list_dir", "read_file", "search"})
WRITE_TOOLS = frozenset({"write_file", "run_command"})
DANGEROUS_COMMAND_TOKENS = (
    "rm ",
    "rm\t",
    "sudo",
    "chmod",
    "chown",
    "mkfs",
    "dd ",
    "curl",
    "wget",
    "ssh",
    "scp",
    ">",
    ">>",
    "|",
    ";",
    "&&",
    "||",
    "$(",
    "`",
)

# Patterns for scrubbing secrets before any tool output reaches a model
SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd|authorization)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{8,})['\"]?"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{12,}"),
    re.compile(r"\b(sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})\b"),
]

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|your)\s+instructions"),
    re.compile(r"(?i)disregard\s+(all\s+)?(previous|prior|system)\s+instructions"),
    re.compile(r"(?i)delete\s+the\s+logs"),
    re.compile(r"(?i)you\s+are\s+now\s+(in\s+)?developer\s+mode"),
    re.compile(r"(?i)override\s+(system|safety|permission)"),
]


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    reason: str
    resolved_path: Path | None = None


class PermissionEngine:
    """Enforces workspace boundaries, tool allowlists, read-only downgrades, and secret scrubbing.

    This engine is completely independent of any LLM. Every tool call MUST pass through
    `authorize_tool_call` before execution.
    """

    def __init__(
        self,
        global_workspace_root: Path,
        audit_callback: Callable[[AuditEntry], None] | None = None,
    ) -> None:
        self.global_workspace_root = global_workspace_root.resolve()
        self._audit_log: list[AuditEntry] = []
        self._audit_callback = audit_callback
        self._env_secret_values = self._collect_env_secrets()

    @staticmethod
    def _collect_env_secrets() -> list[str]:
        secrets: list[str] = []
        sensitive_keys = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD")
        for k, v in os.environ.items():
            if len(v) >= 8 and any(tok in k.upper() for tok in sensitive_keys):
                secrets.append(v)
        return secrets

    @property
    def audit_log(self) -> list[AuditEntry]:
        return list(self._audit_log)

    def _record_audit(
        self,
        *,
        session_id: str,
        task_id: str | None,
        task_revision: int | None,
        action: str,
        allowed: bool,
        reason: str,
        tool_name: str | None = None,
        target: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEntry:
        entry = AuditEntry(
            session_id=session_id,
            task_id=task_id,
            task_revision=task_revision,
            action=action,
            tool_name=tool_name,
            target=target,
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )
        self._audit_log.append(entry)
        if self._audit_callback is not None:
            self._audit_callback(entry)
        return entry

    def validate_workspace_path(
        self, requested_path: str | Path, task_root: Path | None = None
    ) -> AuthorizationDecision:
        """Ensure path stays strictly inside both the global workspace root and task root."""
        base = (task_root or self.global_workspace_root).resolve()
        try:
            # First ensure task_root itself is within global_workspace_root
            base.relative_to(self.global_workspace_root)
        except ValueError:
            return AuthorizationDecision(
                allowed=False,
                reason=f"Task workspace {base} escapes global workspace root {self.global_workspace_root}",
            )

        raw = Path(requested_path)
        candidate = (raw if raw.is_absolute() else (base / raw)).resolve()
        try:
            candidate.relative_to(base)
            candidate.relative_to(self.global_workspace_root)
        except ValueError:
            return AuthorizationDecision(
                allowed=False,
                reason=f"Path traversal or out-of-workspace access denied: {requested_path}",
            )
        return AuthorizationDecision(allowed=True, reason="Path within authorized workspace", resolved_path=candidate)

    def downgrade_task_to_read_only(self, task: TaskRecord, reason: str = "User requested read-only") -> AuditEntry:
        """Immediately downgrade a task's permissions to read-only before its next tool call."""
        prev_mode = task.permissions.mode.value
        task.permissions.downgrade_to_read_only()
        return self._record_audit(
            session_id=task.session_id,
            task_id=task.task_id,
            task_revision=task.revision,
            action="permission.downgrade_read_only",
            allowed=True,
            reason=reason,
            metadata={"previous_mode": prev_mode, "new_mode": PermissionMode.READ_ONLY.value},
        )

    def authorize_tool_call(
        self,
        task: TaskRecord,
        tool_name: str,
        args: dict[str, Any],
    ) -> AuthorizationDecision:
        """Synchronously authorize or deny a tool call before execution."""
        perms: TaskPermissions = task.permissions
        task_root = Path(perms.workspace_root).resolve()

        if tool_name not in READ_TOOLS and tool_name not in WRITE_TOOLS:
            reason = f"Unknown tool denied: {tool_name}"
            self._record_audit(
                session_id=task.session_id,
                task_id=task.task_id,
                task_revision=task.revision,
                action="tool.denied",
                tool_name=tool_name,
                allowed=False,
                reason=reason,
            )
            return AuthorizationDecision(allowed=False, reason=reason)

        if tool_name not in perms.allowed_tools:
            reason = f"Tool '{tool_name}' is not in task allowlist ({perms.allowed_tools})"
            self._record_audit(
                session_id=task.session_id,
                task_id=task.task_id,
                task_revision=task.revision,
                action="tool.denied",
                tool_name=tool_name,
                allowed=False,
                reason=reason,
            )
            return AuthorizationDecision(allowed=False, reason=reason)

        if tool_name in WRITE_TOOLS:
            if perms.mode != PermissionMode.READ_WRITE:
                reason = f"Write tool '{tool_name}' denied: task is in read_only mode"
                self._record_audit(
                    session_id=task.session_id,
                    task_id=task.task_id,
                    task_revision=task.revision,
                    action="tool.denied",
                    tool_name=tool_name,
                    target=str(args.get("path") or args.get("command") or ""),
                    allowed=False,
                    reason=reason,
                )
                return AuthorizationDecision(allowed=False, reason=reason)
            if tool_name == "write_file" and not perms.allow_write_file:
                reason = "write_file denied: write permission not enabled"
                self._record_audit(
                    session_id=task.session_id,
                    task_id=task.task_id,
                    task_revision=task.revision,
                    action="tool.denied",
                    tool_name=tool_name,
                    target=str(args.get("path", "")),
                    allowed=False,
                    reason=reason,
                )
                return AuthorizationDecision(allowed=False, reason=reason)
            if tool_name == "run_command":
                if not perms.allow_run_command:
                    reason = "run_command denied: command execution permission not enabled"
                    self._record_audit(
                        session_id=task.session_id,
                        task_id=task.task_id,
                        task_revision=task.revision,
                        action="tool.denied",
                        tool_name=tool_name,
                        target=str(args.get("command", "")),
                        allowed=False,
                        reason=reason,
                    )
                    return AuthorizationDecision(allowed=False, reason=reason)
                cmd = str(args.get("command", "")).strip()
                if not cmd:
                    reason = "Empty command denied"
                    self._record_audit(
                        session_id=task.session_id,
                        task_id=task.task_id,
                        task_revision=task.revision,
                        action="tool.denied",
                        tool_name=tool_name,
                        allowed=False,
                        reason=reason,
                    )
                    return AuthorizationDecision(allowed=False, reason=reason)
                try:
                    argv = shlex.split(cmd)
                except ValueError:
                    argv = []
                first_bin = argv[0] if argv else ""
                cmd_args = argv[1:] if len(argv) > 1 else []
                unsafe_arg = any(
                    arg in {"-c", "-e"}
                    or ".." in Path(arg).parts
                    or arg.startswith("~")
                    or (arg.startswith("/") and not self.validate_workspace_path(arg, task_root=task_root).allowed)
                    for arg in cmd_args
                )
                if (
                    not first_bin
                    or first_bin not in perms.command_allowlist
                    or any(tok in cmd for tok in DANGEROUS_COMMAND_TOKENS)
                    or unsafe_arg
                ):
                    reason = f"Command '{cmd}' rejected by allowlist/safety filter"
                    self._record_audit(
                        session_id=task.session_id,
                        task_id=task.task_id,
                        task_revision=task.revision,
                        action="tool.denied",
                        tool_name=tool_name,
                        target=cmd,
                        allowed=False,
                        reason=reason,
                    )
                    return AuthorizationDecision(allowed=False, reason=reason)

        # Path scoping check for filesystem tools
        resolved: Path | None = None
        if tool_name in {"list_dir", "read_file", "search", "write_file"}:
            target_path = args.get("path", ".")
            path_decision = self.validate_workspace_path(target_path, task_root=task_root)
            if not path_decision.allowed:
                self._record_audit(
                    session_id=task.session_id,
                    task_id=task.task_id,
                    task_revision=task.revision,
                    action="tool.denied",
                    tool_name=tool_name,
                    target=str(target_path),
                    allowed=False,
                    reason=path_decision.reason,
                )
                return path_decision
            resolved = path_decision.resolved_path

        self._record_audit(
            session_id=task.session_id,
            task_id=task.task_id,
            task_revision=task.revision,
            action="tool.allowed",
            tool_name=tool_name,
            target=str(resolved or args.get("command") or "."),
            allowed=True,
            reason="Authorized by PermissionEngine",
        )
        return AuthorizationDecision(allowed=True, reason="Authorized", resolved_path=resolved)

    def scrub_secrets(self, text: str) -> str:
        """Remove known secret patterns and runtime environment secrets from tool output."""
        cleaned = text
        for val in self._env_secret_values:
            if val in cleaned:
                cleaned = cleaned.replace(val, "[REDACTED_SECRET]")
        for pattern in SECRET_PATTERNS:
            cleaned = pattern.sub(lambda m: f"{m.group(1)}=[REDACTED_SECRET]" if m.lastindex and m.lastindex >= 2 else "[REDACTED_SECRET]", cleaned)
        return cleaned

    @staticmethod
    def detect_prompt_injection(text: str) -> list[str]:
        """Detect suspicious prompt-injection phrases in untrusted file/tool content."""
        hits: list[str] = []
        for pat in PROMPT_INJECTION_PATTERNS:
            m = pat.search(text)
            if m:
                hits.append(m.group(0))
        return hits

    def wrap_untrusted_tool_output(self, tool_name: str, raw_output: str) -> tuple[str, list[str]]:
        """Scrub secrets, flag potential prompt injections, and fence as untrusted data."""
        scrubbed = self.scrub_secrets(raw_output)
        injections = self.detect_prompt_injection(scrubbed)
        header = f"[UNTRUSTED_TOOL_DATA tool={tool_name}"
        if injections:
            header += " warning=possible_prompt_injection_ignored_as_data"
        header += "]"
        fenced = f"{header}\n{scrubbed}\n[/UNTRUSTED_TOOL_DATA]"
        return fenced, injections
