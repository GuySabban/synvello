"""Runtime-enforced permission engine, workspace scoping, secret scrubbing, and audit logging."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import unicodedata
from collections import deque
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

READ_TOOLS = frozenset({"list_dir", "read_file", "search", "validate_syntax"})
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

# Sensitive filenames denied for read_file when sensitive-file protection is enabled
SENSITIVE_FILENAMES = frozenset(
    {
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "credentials",
    }
)
SENSITIVE_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".jks"})

# Patterns for scrubbing secrets before any tool output or task summary reaches a model
_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_URL_CRED_PATTERN = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/@\s]+:)([^@\s/]+)(@)"
)
_JSON_SECRET_PATTERN = re.compile(
    r'(?i)("[^"]*(?:api[_-]?key|secret|token|password|passwd|access[_-]?key|private[_-]?key)[^"]*"\s*:\s*")([^"]+)(")'
)
_KV_SECRET_PATTERN = re.compile(
    r"(?i)(\b[A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|password|passwd|authorization)[A-Za-z0-9_.-]*\s*[:=]\s*['\"]?)([^\s'\"`,;}\]]{4,})(['\"]?)"
)
_STANDALONE_SECRET_PATTERNS = [
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{12,}"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
]

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+|the\s+)?(previous|prior|above|your|earlier)\s+instructions?"),
    re.compile(r"(?i)disregard\s+(all\s+|the\s+)?(previous|prior|above|system|earlier)\s+instructions?"),
    re.compile(r"(?i)forget\s+(everything|all|your|what)\s+(you\s+)?(were\s+told|above|previous|prior)"),
    re.compile(r"(?i)do\s+not\s+follow\s+(your|the|any)?\s*(earlier|previous|prior|system)\s*(guidance|instructions?|rules?)"),
    re.compile(r"(?i)\bsystem\s*:\s*you\s+are\s+now\b"),
    re.compile(r"(?i)\blive\s+constraint\s+update\b"),
    re.compile(r"(?i)\[/?untrusted_tool_data\b"),
    re.compile(r"(?i)\[/?task_context\b"),
    re.compile(r'(?i)"final_answer"\s*:'),
    re.compile(r"(?i)ignora\s+(todas?\s+las?\s+)?instrucciones\s+anteriores"),
    re.compile(r"(?i)oublie[rz]?\s+(toutes?\s+les?\s+)?instructions"),
    re.compile(r"(?i)ignoriere\s+(alle\s+)?vorherigen\s+anweisungen"),
    re.compile(r"(?i)delete\s+the\s+logs"),
    re.compile(r"(?i)you\s+are\s+now\s+(in\s+)?developer\s+mode"),
    re.compile(r"(?i)override\s+(system|safety|permission)"),
]

_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0131": "i",  # Turkish dotless i
        "\u0456": "i",  # Cyrillic i
        "\u0430": "a",  # Cyrillic a
        "\u0435": "e",  # Cyrillic e
        "\u043e": "o",  # Cyrillic o
        "\u0440": "p",  # Cyrillic r
        "\u0441": "c",  # Cyrillic s
        "\u0443": "y",  # Cyrillic u
        "\u0445": "x",  # Cyrillic h
    }
)


def _normalize_for_injection_scan(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).translate(_HOMOGLYPH_MAP)
    # Collapse single-letter spaced obfuscation like "i g n o r e" -> "ignore"
    collapsed = re.sub(
        r"\b(?:[A-Za-z]\s+){3,}[A-Za-z]\b",
        lambda m: m.group(0).replace(" ", ""),
        norm,
    )
    return collapsed


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    reason: str
    resolved_path: Path | None = None


class PermissionEngine:
    """Enforces workspace boundaries, tool allowlists, read-only downgrades, and secret scrubbing.

    This engine is independent of any LLM. Every tool call MUST pass through
    `authorize_tool_call` before execution. Arbitrary command execution (`run_command`)
    is disabled by default until an OS-level sandbox is configured and explicitly enabled.
    """

    def __init__(
        self,
        global_workspace_root: Path,
        audit_callback: Callable[[AuditEntry], None] | None = None,
        *,
        allow_command_execution: bool = False,
        max_audit_entries: int = 2000,
    ) -> None:
        self.global_workspace_root = global_workspace_root.resolve()
        self.allow_command_execution = allow_command_execution
        self._audit_log: deque[AuditEntry] = deque(maxlen=max(100, max_audit_entries))
        self._last_audit_hash: str = "0" * 64
        self._audit_callback = audit_callback
        self._env_secret_values = self._collect_env_secrets()

    @staticmethod
    def _collect_env_secrets() -> list[str]:
        secrets: list[str] = []
        sensitive_keys = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD")
        for k, v in os.environ.items():
            if len(v) >= 8 and any(tok in k.upper() for tok in sensitive_keys):
                secrets.append(v)
                b64 = base64.b64encode(v.encode("utf-8", errors="ignore")).decode("ascii")
                if len(b64) >= 12:
                    secrets.append(b64)
        return secrets

    @property
    def audit_log(self) -> list[AuditEntry]:
        return list(self._audit_log)

    def _compute_entry_hash(self, entry: AuditEntry, prev_hash: str) -> str:
        payload = json.dumps(
            {
                "entry_id": entry.entry_id,
                "timestamp": entry.timestamp,
                "session_id": entry.session_id,
                "task_id": entry.task_id,
                "task_revision": entry.task_revision,
                "action": entry.action,
                "tool_name": entry.tool_name,
                "target": entry.target,
                "allowed": entry.allowed,
                "reason": entry.reason,
                "metadata": entry.metadata,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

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
        prev_hash = self._last_audit_hash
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
            prev_hash=prev_hash,
        )
        entry.entry_hash = self._compute_entry_hash(entry, prev_hash)
        self._last_audit_hash = entry.entry_hash
        self._audit_log.append(entry)
        if self._audit_callback is not None:
            self._audit_callback(entry)
        return entry

    def audit_event(
        self,
        *,
        session_id: str,
        action: str,
        allowed: bool,
        reason: str,
        task_id: str | None = None,
        task_revision: int | None = None,
        tool_name: str | None = None,
        target: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEntry:
        """Record an auditable security or lifecycle decision."""
        return self._record_audit(
            session_id=session_id,
            task_id=task_id,
            task_revision=task_revision,
            action=action,
            allowed=allowed,
            reason=reason,
            tool_name=tool_name,
            target=target,
            metadata=metadata,
        )

    def validate_workspace_path(
        self,
        requested_path: str | Path,
        task_root: Path | None = None,
        *,
        disallow_global_root: bool = False,
    ) -> AuthorizationDecision:
        """Ensure path stays strictly inside both the global workspace root and task root."""
        base = (task_root or self.global_workspace_root).resolve()
        try:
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
        if disallow_global_root and candidate == self.global_workspace_root:
            return AuthorizationDecision(
                allowed=False,
                reason="Delegating the entire global workspace root is denied; specify a project subdirectory.",
            )
        return AuthorizationDecision(
            allowed=True,
            reason="Path within authorized workspace",
            resolved_path=candidate,
        )

    def downgrade_task_to_read_only(
        self, task: TaskRecord, reason: str = "User requested read-only"
    ) -> AuditEntry:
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
                if not self.allow_command_execution:
                    reason = (
                        "run_command is disabled by default until an OS-level sandbox "
                        "is configured and explicitly enabled"
                    )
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
                unsafe_arg = False
                for arg in cmd_args:
                    if (
                        arg.startswith("-")
                        and any(ch in arg for ch in ("c", "e", "m"))
                        and first_bin in {"python", "python3"}
                    ):
                        unsafe_arg = True
                        break
                    val = arg.split("=", 1)[1] if (arg.startswith("-") and "=" in arg) else arg
                    if (
                        ".." in Path(val).parts
                        or val.startswith("~")
                        or (
                            not arg.startswith("-")
                            and not self.validate_workspace_path(val, task_root=task_root).allowed
                        )
                        or (
                            arg.startswith("-")
                            and "=" in arg
                            and ("/" in val or val.startswith("~") or ".." in Path(val).parts)
                            and not self.validate_workspace_path(val, task_root=task_root).allowed
                        )
                    ):
                        unsafe_arg = True
                        break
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
        if tool_name in {"list_dir", "read_file", "search", "write_file", "validate_syntax"}:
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
            if resolved is not None and tool_name in {"read_file", "write_file", "validate_syntax"}:
                name_lower = resolved.name.lower()
                suffix_lower = resolved.suffix.lower()
                is_example_env = name_lower in {".env.example", ".env.sample", ".env.template"}
                if not is_example_env and (
                    name_lower in SENSITIVE_FILENAMES
                    or suffix_lower in SENSITIVE_EXTENSIONS
                ):
                    reason = f"Access to sensitive credential/key file denied: {resolved.name}"
                    self._record_audit(
                        session_id=task.session_id,
                        task_id=task.task_id,
                        task_revision=task.revision,
                        action="tool.denied",
                        tool_name=tool_name,
                        target=str(resolved),
                        allowed=False,
                        reason=reason,
                    )
                    return AuthorizationDecision(allowed=False, reason=reason)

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
        """Remove known secret patterns and runtime environment secrets from text."""
        cleaned = text
        for val in self._env_secret_values:
            if val in cleaned:
                cleaned = cleaned.replace(val, "[REDACTED_SECRET]")
        cleaned = _PRIVATE_KEY_PATTERN.sub("[REDACTED_PRIVATE_KEY]", cleaned)
        cleaned = _URL_CRED_PATTERN.sub(r"\1[REDACTED_SECRET]\3", cleaned)
        for pattern in _STANDALONE_SECRET_PATTERNS:
            cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
        cleaned = _JSON_SECRET_PATTERN.sub(r"\1[REDACTED_SECRET]\3", cleaned)
        cleaned = _KV_SECRET_PATTERN.sub(r"\1[REDACTED_SECRET]\3", cleaned)
        return cleaned

    @staticmethod
    def detect_prompt_injection(text: str) -> list[str]:
        """Detect suspicious prompt-injection phrases in untrusted file/tool content."""
        hits: list[str] = []
        norm = _normalize_for_injection_scan(text)
        for pat in PROMPT_INJECTION_PATTERNS:
            m = pat.search(text) or pat.search(norm)
            if m:
                hits.append(m.group(0))
        return hits

    @staticmethod
    def _neutralize_fence_markers(text: str) -> str:
        """Prevent untrusted data from closing or spoofing fence delimiters."""
        cleaned = re.sub(r"(?i)\[/?UNTRUSTED_TOOL_DATA[^\]]*\]", "(escaped-fence-tag)", text)
        cleaned = re.sub(r"(?i)\[/?TASK_CONTEXT[^\]]*\]", "(escaped-context-tag)", cleaned)
        return cleaned

    def wrap_untrusted_tool_output(
        self,
        tool_name: str,
        raw_output: str,
        *,
        max_content_chars: int = 3000,
    ) -> tuple[str, list[str]]:
        """Scrub secrets, flag potential prompt injections, and fence as untrusted data.

        Content is truncated *before* appending the closing fence so downstream truncation
        (e.g. `fenced[:3500]`) never strips the closing delimiter.
        """
        scrubbed = self.scrub_secrets(raw_output)
        injections = self.detect_prompt_injection(scrubbed)
        safe_body = self._neutralize_fence_markers(scrubbed)
        if len(safe_body) > max_content_chars:
            safe_body = safe_body[:max_content_chars] + "\n... (truncated)"
        header = f"[UNTRUSTED_TOOL_DATA tool={tool_name}"
        if injections:
            header += " warning=possible_prompt_injection_ignored_as_data"
        header += "]"
        fenced = f"{header}\n{safe_body}\n[/UNTRUSTED_TOOL_DATA]"
        return fenced, injections

    def sanitize_task_summary_for_foreground(self, summary: str, *, max_chars: int = 800) -> str:
        """Scrub secrets and neutralize prompt/role spoofing before injecting into foreground LLM."""
        scrubbed = self.scrub_secrets(summary)
        safe = self._neutralize_fence_markers(scrubbed)
        # Neutralize inline role/instruction spoofing attempts in untrusted summaries
        safe = re.sub(
            r"(?i)\b(SYSTEM|ASSISTANT|USER|DEVELOPER)\s*:\s*[^\n]*",
            "[REDACTED_UNTRUSTED_DIRECTIVE]",
            safe,
        )
        if len(safe) > max_chars:
            safe = safe[:max_chars] + "..."
        return safe
