"""Permission-scoped tool implementations for Synvello background agents."""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synvello.events.types import TaskRecord
from synvello.permissions.engine import PermissionEngine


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
4. write_file(path="...", content="...") - Write a file (ONLY if write permission is granted; denied in read-only mode).
5. run_command(command="...") - Run an allowlisted read/check command (ONLY if command permission is granted).
"""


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

        try:
            if tool_name == "list_dir":
                raw = await asyncio.to_thread(self._list_dir, decision.resolved_path)
            elif tool_name == "read_file":
                max_lines = int(args.get("max_lines", 120))
                raw = await asyncio.to_thread(self._read_file, decision.resolved_path, max_lines)
            elif tool_name == "search":
                query = str(args.get("query", ""))
                task_root = Path(task.permissions.workspace_root).resolve()
                raw = await asyncio.to_thread(self._search, decision.resolved_path, query, task_root)
            elif tool_name == "write_file":
                content = str(args.get("content", ""))
                raw = await asyncio.to_thread(self._write_file, decision.resolved_path, content)
            elif tool_name == "run_command":
                cmd = str(args.get("command", ""))
                raw = await self._run_command(Path(task.permissions.workspace_root), cmd)
            else:
                return ToolExecutionResult(
                    tool_name=tool_name,
                    allowed=False,
                    output="",
                    error=f"Unsupported tool: {tool_name}",
                )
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
    def _list_dir(target: Path | None) -> str:
        if target is None or not target.exists():
            return "Directory does not exist."
        if target.is_file():
            return f"File: {target.name} ({target.stat().st_size} bytes)"
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        lines = []
        for entry in entries[:100]:
            kind = "DIR " if entry.is_dir() else "FILE"
            size = "" if entry.is_dir() else f" ({entry.stat().st_size}B)"
            lines.append(f"{kind} {entry.name}{size}")
        return "\n".join(lines) if lines else "(empty directory)"

    @staticmethod
    def _read_file(target: Path | None, max_lines: int = 120) -> str:
        if target is None or not target.exists():
            return "File not found."
        if target.is_dir():
            return "Path is a directory; use list_dir."
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        clipped = lines[: max(1, min(max_lines, 300))]
        suffix = f"\n... ({len(lines) - len(clipped)} more lines)" if len(lines) > len(clipped) else ""
        return "\n".join(f"{i + 1}: {line}" for i, line in enumerate(clipped)) + suffix

    def _search(self, root: Path | None, query: str, task_root: Path) -> str:
        if root is None or not root.exists():
            return "Search root not found."
        if not query.strip():
            return "Empty search query."
        q_lower = query.lower()
        hits: list[str] = []
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files[:200]:
            # Re-verify symlink targets stay inside the authorized workspace
            if not self.permissions.validate_workspace_path(path, task_root=task_root).allowed:
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if q_lower in line.lower():
                    rel = path.relative_to(root) if root.is_dir() else path.name
                    hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= 40:
                        return "\n".join(hits) + "\n... (results truncated)"
        return "\n".join(hits) if hits else f"No matches for '{query}'."

    @staticmethod
    def _write_file(target: Path | None, content: str) -> str:
        if target is None:
            return "Invalid target path."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {target.name}."

    @staticmethod
    async def _run_command(cwd: Path, command: str) -> str:
        argv = shlex.split(command)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return "Command timed out after 15s."
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise
        out = stdout.decode("utf-8", errors="replace")[:3000]
        err = stderr.decode("utf-8", errors="replace")[:1500]
        return f"exit_code={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}".strip()
