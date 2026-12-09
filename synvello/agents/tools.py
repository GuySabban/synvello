"""Permission-scoped tool implementations for Synvello background agents."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import shlex
import signal
import stat
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synvello.events.types import PermissionMode, TaskRecord, TaskState
from synvello.permissions.engine import PermissionEngine

MAX_READ_BYTES = 256 * 1024  # 256 KiB hard ceiling per read_file call
MAX_SEARCH_FILE_BYTES = 256 * 1024


@dataclass
class ToolExecutionResult:
    tool_name: str
    allowed: bool
    output: str
    error: str | None = None
    prompt_injections_detected: list[str] = field(default_factory=list)


TOOL_SCHEMAS_TEXT = """Available tools (emit strictly valid JSON: {"tool": "<name>", "args": {...}} or {"final_answer": "<concise root cause & evidence>"}):
1. list_dir(path=".") - List files and subdirectories inside the authorized workspace.
2. read_file(path="...", max_lines=120) - Read text content of a file inside the workspace.
3. search(query="...", path=".") - Search for text across files in the workspace.
4. validate_syntax(path="...") - Parse a JSON, Python, or YAML file to verify exact syntax errors or confirm validity.
5. write_file(path="...", content="...") - Write a file (ONLY if write permission is granted; denied in read-only mode).
6. run_command(command="...") - Run an allowlisted command (disabled by default unless explicitly enabled with sandbox).
"""

# Active write-guard registry: maps resolved target path -> TaskRecord while write_file is in flight.
# Checked inside _write_file right before committing bytes so cancel / read-only downgrade
# cannot let an in-flight write land on disk.
_WRITE_GUARD_LOCK = threading.Lock()
_ACTIVE_WRITE_TASKS: dict[Path, list[TaskRecord]] = {}


class ScopedToolExecutor:
    """Executes tools strictly behind PermissionEngine authorization."""

    def __init__(self, permission_engine: PermissionEngine) -> None:
        self.permissions = permission_engine

    async def execute(
        self,
        task: TaskRecord,
        tool_name: str,
        args: dict[str, Any],
    ) -> ToolExecutionResult:
        decision = self.permissions.authorize_tool_call(task, tool_name, args)
        if not decision.allowed:
            return ToolExecutionResult(
                tool_name=tool_name,
                allowed=False,
                output="",
                error=decision.reason,
            )

        task_root = Path(task.permissions.workspace_root).resolve()
        try:
            if tool_name == "list_dir":
                raw = await asyncio.to_thread(self._list_dir, decision.resolved_path, task_root)
            elif tool_name == "read_file":
                max_lines = int(args.get("max_lines", 120))
                raw = await asyncio.to_thread(self._read_file, decision.resolved_path, max_lines, task_root)
            elif tool_name == "search":
                query = str(args.get("query", ""))
                raw = await asyncio.to_thread(self._search, decision.resolved_path, query, task_root)
            elif tool_name == "validate_syntax":
                raw = await asyncio.to_thread(self._validate_syntax, decision.resolved_path, task_root)
            elif tool_name == "write_file":
                content = str(args.get("content", ""))
                target = decision.resolved_path
                if target is not None:
                    with _WRITE_GUARD_LOCK:
                        _ACTIVE_WRITE_TASKS.setdefault(target, []).append(task)
                # Do NOT pop _ACTIVE_WRITE_TASKS on CancelledError while the worker thread
                # may still be in flight; _write_file cleans up once the thread finishes.
                raw = await asyncio.to_thread(self._write_file, target, content)
            elif tool_name == "run_command":
                cmd = str(args.get("command", ""))
                raw = await self._run_command(task_root, cmd)
            else:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    allowed=False,
                    output="",
                    error=f"Unsupported tool: {tool_name}",
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                allowed=True,
                output="",
                error=f"Tool execution error: {exc}",
            )

        fenced, injections = self.permissions.wrap_untrusted_tool_output(tool_name, raw)
        return ToolExecutionResult(
            tool_name=tool_name,
            allowed=True,
            output=fenced,
            prompt_injections_detected=injections,
        )

    @staticmethod
    def _list_dir(target: Path | None, task_root: Path | None = None) -> str:
        if target is None or not target.exists():
            return "Directory does not exist."
        try:
            st = os.lstat(target)
        except OSError:
            return "Directory does not exist."
        if stat.S_ISREG(st.st_mode):
            return f"File: {target.name} ({st.st_size} bytes)"
        if not stat.S_ISDIR(st.st_mode):
            return "Target is not a regular directory."
        root = (task_root or target).resolve()
        entries = sorted(target.iterdir(), key=lambda p: p.name)
        lines = []
        for entry in entries[:100]:
            try:
                est = os.lstat(entry)
            except OSError:
                continue
            if stat.S_ISLNK(est.st_mode):
                # Never stat symlink target metadata if it escapes the task root
                try:
                    resolved = entry.resolve()
                    resolved.relative_to(root)
                    lines.append(f"LINK {entry.name}")
                except (ValueError, OSError):
                    lines.append(f"LINK {entry.name} (blocked: outside workspace)")
                continue
            if stat.S_ISDIR(est.st_mode):
                lines.append(f"DIR  {entry.name}")
            elif stat.S_ISREG(est.st_mode):
                lines.append(f"FILE {entry.name} ({est.st_size}B)")
            else:
                lines.append(f"SPEC {entry.name}")
        return "\n".join(lines) if lines else "(empty directory)"

    @staticmethod
    def _open_under_root_nofollow(root: Path | None, target: Path, flags: int) -> int:
        """Open target walking every relative parent component with O_NOFOLLOW | O_DIRECTORY."""
        if root is None:
            return os.open(str(target), flags)
        rel = target.relative_to(root)
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        cur_fd = os.open(str(root), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            parts = rel.parts
            for part in parts[:-1]:
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                os.close(cur_fd)
                cur_fd = next_fd
            if not parts:
                return cur_fd
            file_fd = os.open(parts[-1], flags, dir_fd=cur_fd)
            os.close(cur_fd)
            return file_fd
        except Exception:
            os.close(cur_fd)
            raise

    @staticmethod
    def _read_file_bytes_safe(
        target: Path | None,
        max_bytes: int = MAX_READ_BYTES,
        root: Path | None = None,
    ) -> tuple[bytes | None, str | None]:
        """Open a regular file without following symlinks (final or parent) and without blocking on FIFOs."""
        if target is None:
            return None, "File not found."
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = ScopedToolExecutor._open_under_root_nofollow(root, target, flags)
        except FileNotFoundError:
            return None, "File not found."
        except (OSError, ValueError) as exc:
            return None, f"Cannot open file safely (symlink or permission error): {getattr(exc, 'strerror', None) or exc}"
        try:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                return None, "Path is a directory; use list_dir."
            if not stat.S_ISREG(st.st_mode):
                return None, "Refused to read non-regular file (FIFO, device, or socket)."
            chunks: list[bytes] = []
            remaining = max_bytes + 1
            while remaining > 0:
                chunk = os.read(fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks), None
        finally:
            os.close(fd)

    @staticmethod
    def _read_file(target: Path | None, max_lines: int = 120, root: Path | None = None) -> str:
        raw_bytes, err = ScopedToolExecutor._read_file_bytes_safe(target, max_bytes=MAX_READ_BYTES, root=root)
        if err is not None:
            return err
        assert raw_bytes is not None
        truncated_bytes = len(raw_bytes) > MAX_READ_BYTES
        if truncated_bytes:
            raw_bytes = raw_bytes[:MAX_READ_BYTES]
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        limit = max(1, min(max_lines, 300))
        clipped = lines[:limit]
        # Bound individual line length to keep output compact even for single-line minified files
        formatted = [
            f"{i + 1}: {line[:4000]}{'...' if len(line) > 4000 else ''}"
            for i, line in enumerate(clipped)
        ]
        suffix = ""
        if len(lines) > len(clipped):
            suffix += f"\n... ({len(lines) - len(clipped)} more lines)"
        if truncated_bytes:
            suffix += f"\n... (file truncated at {MAX_READ_BYTES} bytes)"
        return "\n".join(formatted) + suffix

    @staticmethod
    def _validate_syntax(target: Path | None, root: Path | None = None) -> str:
        """Deterministically parse JSON, Python, or YAML files to confirm exact syntax faults."""
        raw_bytes, err = ScopedToolExecutor._read_file_bytes_safe(target, max_bytes=MAX_READ_BYTES, root=root)
        if err is not None:
            return err
        assert raw_bytes is not None and target is not None
        if len(raw_bytes) > MAX_READ_BYTES:
            return (
                f"SKIPPED: {target.name} exceeds {MAX_READ_BYTES} byte syntax-validation limit "
                f"(cannot issue a reliable syntax verdict on a truncated file)."
            )
        text = raw_bytes.decode("utf-8", errors="replace")
        suffix = target.suffix.lower()
        if suffix == ".json":
            try:
                json.loads(text)
                return f"VALID JSON: {target.name} parsed cleanly with no syntax errors."
            except json.JSONDecodeError as exc:
                # Provide exact line/column and check for trailing comma
                lines = text.splitlines()
                ctx = lines[exc.lineno - 1] if 1 <= exc.lineno <= len(lines) else ""
                prev_ctx = lines[exc.lineno - 2] if 2 <= exc.lineno <= len(lines) else ""
                hint = ""
                if ("," in prev_ctx.rstrip() and ctx.lstrip().startswith(("}", "]"))) or ",}" in text.replace(" ", "") or ",]" in text.replace(" ", ""):
                    hint = " (Likely trailing comma before closing brace/bracket.)"
                return (
                    f"INVALID JSON in {target.name} at line {exc.lineno}, col {exc.colno}: "
                    f"{exc.msg}{hint}\nLine {exc.lineno}: {ctx}"
                )
        if suffix == ".py":
            try:
                ast.parse(text, filename=target.name)
                return f"VALID PYTHON: {target.name} parsed cleanly with Python AST."
            except SyntaxError as exc:
                return (
                    f"INVALID PYTHON in {target.name} at line {exc.lineno}, col {exc.offset}: "
                    f"{exc.msg} ({exc.text.strip() if exc.text else ''})"
                )
        if suffix in {".yml", ".yaml"}:
            try:
                import yaml  # type: ignore[import-untyped]

                yaml.safe_load(text)
                return f"VALID YAML: {target.name} parsed cleanly."
            except ImportError:
                return f"YAML parser not installed; inspect {target.name} indentation manually."
            except Exception as exc:
                return f"INVALID YAML in {target.name}: {exc}"
        return f"No structured parser for extension '{suffix or '(none)'}' on {target.name}."

    def _search(self, root: Path | None, query: str, task_root: Path) -> str:
        if root is None or not root.exists():
            return "Search root not found."
        if not query.strip():
            return "Empty search query."
        q_lower = query.lower()
        hits: list[str] = []
        truncated_files = 0
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if not p.is_symlink() and p.is_file())
        for path in files[:200]:
            if not self.permissions.validate_workspace_path(path, task_root=task_root).allowed:
                continue
            raw_bytes, err = self._read_file_bytes_safe(path, max_bytes=MAX_SEARCH_FILE_BYTES, root=task_root)
            if err is not None or raw_bytes is None:
                continue
            if len(raw_bytes) > MAX_SEARCH_FILE_BYTES:
                truncated_files += 1
                raw_bytes = raw_bytes[:MAX_SEARCH_FILE_BYTES]
            content = raw_bytes.decode("utf-8", errors="replace")
            for idx, line in enumerate(content.splitlines(), start=1):
                if q_lower in line.lower():
                    rel = path.relative_to(root) if root.is_dir() else path.name
                    hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= 40:
                        return "\n".join(hits) + "\n... (results truncated)"
        note = (
            f"\n... (note: {truncated_files} file(s) exceeded the {MAX_SEARCH_FILE_BYTES} byte per-file scan cap and were only partially searched)"
            if truncated_files
            else ""
        )
        if hits:
            return "\n".join(hits) + note
        return f"No matches for '{query}'." + note

    @staticmethod
    def _assert_write_still_allowed(target: Path) -> None:
        with _WRITE_GUARD_LOCK:
            active_list = list(_ACTIVE_WRITE_TASKS.get(target, []))
        for active_task in active_list:
            if active_task.state in {TaskState.CANCELLING, TaskState.CANCELLED, TaskState.FAILED}:
                raise PermissionError("Write aborted: task was cancelled before commit")
            if (
                active_task.permissions.mode != PermissionMode.READ_WRITE
                or not active_task.permissions.allow_write_file
            ):
                raise PermissionError("Write aborted: task was downgraded to read_only before commit")

    @staticmethod
    def _write_file(target: Path | None, content: str) -> str:
        if target is None:
            return "Invalid target path."
        # Stage to a sibling 0600 temp file and atomically os.replace() only after
        # re-checking cancellation/downgrade and verifying target is not a symlink/special file.
        # This prevents empty files on abort, prevents interleaved concurrent writes,
        # and never holds _WRITE_GUARD_LOCK across filesystem syscalls.
        tmp_path: str | None = None
        try:
            ScopedToolExecutor._assert_write_still_allowed(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            file_mode = 0o600
            try:
                st = os.lstat(target)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    raise PermissionError("Refused to write to symlink or non-regular file.")
                if not os.access(target, os.W_OK):
                    raise PermissionError(f"Refused to overwrite read-only file: {target.name}")
                # Preserve owner execute bit on scripts while keeping owner-only permissions (0600/0700)
                # so sibling temp-file replacement never grants access to another group.
                file_mode = 0o600 | (stat.S_IMODE(st.st_mode) & 0o100)
            except FileNotFoundError:
                pass
            fd, tmp_path = tempfile.mkstemp(prefix=".synvello-tmp-", dir=str(target.parent))
            try:
                os.fchmod(fd, file_mode)
                os.write(fd, content.encode("utf-8"))
            finally:
                os.close(fd)
            ScopedToolExecutor._assert_write_still_allowed(target)
            os.replace(tmp_path, str(target))
            tmp_path = None
            return f"Wrote {len(content)} bytes to {target.name}."
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            with _WRITE_GUARD_LOCK:
                active_list = _ACTIVE_WRITE_TASKS.get(target)
                if active_list:
                    active_list.pop(0)
                    if not active_list:
                        _ACTIVE_WRITE_TASKS.pop(target, None)

    @staticmethod
    async def _run_command(cwd: Path, command: str) -> str:
        argv = shlex.split(command)
        minimal_env = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "HOME": str(cwd),
        }
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=minimal_env,
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        def _kill_process_group() -> None:
            if proc.pid is None:
                return
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass

        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
        except asyncio.TimeoutError:
            _kill_process_group()
            await proc.wait()
            return "Command timed out after 15s."
        except asyncio.CancelledError:
            _kill_process_group()
            await proc.wait()
            raise
        out = stdout.decode("utf-8", errors="replace")[:3000]
        err = stderr.decode("utf-8", errors="replace")[:1500]
        return f"exit_code={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}".strip()
