"""SQLite persistence for sessions, conversation turns, tasks, and audit logs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite

from synvello.events.types import AuditEntry, TaskRecord, TaskState


class MemoryStore:
    """Async SQLite store (assignment §6.D)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                persona TEXT
            );
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                epoch INTEGER NOT NULL,
                generation_id INTEGER,
                timestamp REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                state TEXT NOT NULL,
                goal TEXT NOT NULL,
                workspace_path TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                entry_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task_id TEXT,
                task_revision INTEGER,
                action TEXT NOT NULL,
                tool_name TEXT,
                target TEXT,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL DEFAULT '',
                entry_hash TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        await self._conn.commit()
        # Migrate pre-existing audit_log tables created before hash-chaining columns existed
        async with self._conn.execute("PRAGMA table_info(audit_log)") as cur:
            cols = {row[1] for row in await cur.fetchall()}
        if "prev_hash" not in cols:
            await self._conn.execute(
                "ALTER TABLE audit_log ADD COLUMN prev_hash TEXT NOT NULL DEFAULT ''"
            )
        if "entry_hash" not in cols:
            await self._conn.execute(
                "ALTER TABLE audit_log ADD COLUMN entry_hash TEXT NOT NULL DEFAULT ''"
            )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def save_session(self, session_id: str, persona: str = "") -> None:
        if self._conn is None:
            return
        await self._conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at, persona) VALUES (?, ?, ?)",
            (session_id, time.time(), persona),
        )
        await self._conn.commit()

    async def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        epoch: int,
        generation_id: int | None = None,
    ) -> None:
        if self._conn is None:
            return
        await self._conn.execute(
            "INSERT INTO turns (session_id, role, content, epoch, generation_id, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, role, content, epoch, generation_id, time.time()),
        )
        await self._conn.commit()

    async def upsert_task(self, task: TaskRecord) -> None:
        if self._conn is None:
            return
        await self._conn.execute(
            """
            INSERT INTO tasks (task_id, session_id, revision, state, goal, workspace_path, payload_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                revision=excluded.revision,
                state=excluded.state,
                goal=excluded.goal,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            (
                task.task_id,
                task.session_id,
                task.revision,
                task.state.value,
                task.goal,
                task.workspace_path,
                task.model_dump_json(),
                task.updated_at,
            ),
        )
        await self._conn.commit()

    async def load_tasks(self, limit: int = 200) -> list[TaskRecord]:
        if self._conn is None:
            return []
        cursor = await self._conn.execute(
            "SELECT payload_json FROM tasks ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        tasks: list[TaskRecord] = []
        for (payload_json,) in reversed(rows):
            try:
                tasks.append(TaskRecord.model_validate_json(payload_json))
            except Exception:
                continue
        return tasks

    async def mark_interrupted_tasks(self) -> int:
        """Mark non-terminal tasks left over from a prior process crash/restart as failed."""
        if self._conn is None:
            return 0
        non_terminal = ("created", "queued", "running", "steering_requested", "cancelling")
        cursor = await self._conn.execute(
            "SELECT task_id, payload_json FROM tasks WHERE state IN (?, ?, ?, ?, ?)",
            non_terminal,
        )
        rows = await cursor.fetchall()
        now = time.time()
        count = 0
        for task_id, payload_json in rows:
            try:
                task = TaskRecord.model_validate_json(payload_json)
            except Exception:
                continue
            task.state = TaskState.FAILED
            task.error = "Interrupted by server restart"
            task.progress = "Failed: Interrupted by server restart"
            task.updated_at = now
            task.completed_at = now
            await self.upsert_task(task)
            count += 1
        return count

    async def save_audit(self, entry: AuditEntry) -> None:
        if self._conn is None:
            return
        await self._conn.execute(
            """
            INSERT OR IGNORE INTO audit_log
            (entry_id, session_id, task_id, task_revision, action, tool_name, target, allowed, reason, metadata_json, prev_hash, entry_hash, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.entry_id,
                entry.session_id,
                entry.task_id,
                entry.task_revision,
                entry.action,
                entry.tool_name,
                entry.target,
                1 if entry.allowed else 0,
                entry.reason,
                json.dumps(entry.metadata),
                entry.prev_hash,
                entry.entry_hash,
                entry.timestamp,
            ),
        )
        await self._conn.commit()

    async def list_audit(self, session_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if self._conn is None:
            return []
        if session_id:
            cursor = await self._conn.execute(
                "SELECT entry_id, session_id, task_id, task_revision, action, tool_name, target, allowed, reason, metadata_json, timestamp "
                "FROM audit_log WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit),
            )
        else:
            cursor = await self._conn.execute(
                "SELECT entry_id, session_id, task_id, task_revision, action, tool_name, target, allowed, reason, metadata_json, timestamp "
                "FROM audit_log ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            )
        rows = await cursor.fetchall()
        return [
            {
                "entry_id": r[0],
                "session_id": r[1],
                "task_id": r[2],
                "task_revision": r[3],
                "action": r[4],
                "tool_name": r[5],
                "target": r[6],
                "allowed": bool(r[7]),
                "reason": r[8],
                "metadata": json.loads(r[9]),
                "timestamp": r[10],
            }
            for r in rows
        ]
