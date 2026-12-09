"""Authenticated server boundary, FIFO safety, ordered TTS, and audit-chain regression tests.

Covers the security properties from independent audit `test_sec_server.py` using
properly authenticated clients (token + allowed Origin), plus FIFO non-blocking reads
and audit hash-chain integrity.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from synvello.agents.tools import ScopedToolExecutor
from synvello.config import SynvelloConfig
from synvello.events.types import PermissionMode, TaskPermissions, TaskRecord
from synvello.permissions.engine import PermissionEngine
from synvello.server.app import create_app


@pytest.fixture
def auth_client(tmp_path: Path):
    root = tmp_path / "ws"
    (root / "proj").mkdir(parents=True)
    (root / "proj" / "startup.log").write_text("ERROR x\n")
    cfg = SynvelloConfig(workspace_root=root, db_path=tmp_path / "s.db", speech_enabled=False)
    app = create_app(cfg)
    with TestClient(app) as c:
        c.cfg = cfg  # type: ignore[attr-defined]
        c.proj = str(root / "proj")  # type: ignore[attr-defined]
        c.root = str(root)  # type: ignore[attr-defined]
        c.app_state = app.state.synvello  # type: ignore[attr-defined]
        c.ws_headers = {  # type: ignore[attr-defined]
            "origin": f"http://127.0.0.1:{cfg.port}",
            "authorization": f"Bearer {cfg.auth_token}",
        }
        c.api_headers = {"authorization": f"Bearer {cfg.auth_token}"}  # type: ignore[attr-defined]
        yield c


def _drain_until(ws, typ: str, n: int = 20):
    for _ in range(n):
        ev = ws.receive_json()
        if ev["type"] == typ:
            return ev
    raise AssertionError(f"did not receive {typ}")


def test_authenticated_rest_tasks_and_audit_are_session_scoped(auth_client) -> None:
    with auth_client.websocket_connect("/ws", headers=auth_client.ws_headers) as ws_a:
        sid_a = ws_a.receive_json()["session_id"]
        ws_a.send_json(
            {
                "type": "task.delegate",
                "goal": "PRIVATE-GOAL-A",
                "workspace_path": auth_client.proj,
                "mode": "read_write",
                "allow_write_file": True,
            }
        )
        tid = _drain_until(ws_a, "task.approval_required")["task_id"]

        # Anonymous requests without auth are rejected (401)
        assert auth_client.get("/api/tasks").status_code == 401
        assert auth_client.get("/api/audit").status_code == 401
        # Authenticated requests without session_id are rejected (422)
        assert auth_client.get("/api/tasks", headers=auth_client.api_headers).status_code == 422
        assert auth_client.get("/api/audit", headers=auth_client.api_headers).status_code == 422
        # Authenticated request for a different session cannot see session A's tasks
        resp_other = auth_client.get(
            "/api/tasks", params={"session_id": "other-session"}, headers=auth_client.api_headers
        )
        assert resp_other.status_code == 200
        assert resp_other.json()["tasks"] == []
        # Authenticated request for session A sees its task
        resp_a = auth_client.get(
            "/api/tasks", params={"session_id": sid_a}, headers=auth_client.api_headers
        )
        assert resp_a.status_code == 200
        assert resp_a.json()["tasks"][0]["task_id"] == tid

        # Empty session_id is rejected on both /api/tasks and /api/audit
        assert auth_client.get("/api/tasks", params={"session_id": ""}, headers=auth_client.api_headers).status_code == 422
        assert auth_client.get("/api/audit", params={"session_id": ""}, headers=auth_client.api_headers).status_code == 422
        assert auth_client.get("/api/audit", params={"session_id": "   "}, headers=auth_client.api_headers).status_code == 422

        # Cross-session audit isolation: session A's denied delegation is invisible to other sessions
        ws_a.send_json({"type": "task.delegate", "goal": "bad", "workspace_path": "/etc"})
        _drain_until(ws_a, "permission.denied")
        time.sleep(0.1)
        audit_a = auth_client.get(
            "/api/audit", params={"session_id": sid_a}, headers=auth_client.api_headers
        ).json()["entries"]
        audit_other = auth_client.get(
            "/api/audit", params={"session_id": "other-session"}, headers=auth_client.api_headers
        ).json()["entries"]
        assert len(audit_a) >= 1
        assert audit_other == []

        # Unauthenticated GET / must NOT hand out the bearer token cookie
        r_index = auth_client.get("/")
        assert "synvello_token" not in r_index.cookies
        # Authenticated GET /?token=... sets the HttpOnly cookie
        r_auth_index = auth_client.get("/", params={"token": auth_client.cfg.auth_token})
        assert r_auth_index.cookies.get("synvello_token") == auth_client.cfg.auth_token


def test_out_of_root_and_global_root_delegation_denied_and_audited(auth_client) -> None:
    with auth_client.websocket_connect("/ws", headers=auth_client.ws_headers) as ws:
        sid = ws.receive_json()["session_id"]
        ws.send_json({"type": "task.delegate", "goal": "g", "workspace_path": "/etc"})
        _drain_until(ws, "permission.denied")
        ws.send_json({"type": "task.delegate", "goal": "g", "workspace_path": auth_client.root})
        _drain_until(ws, "permission.denied")
        time.sleep(0.15)
        entries = auth_client.get(
            "/api/audit", params={"session_id": sid}, headers=auth_client.api_headers
        ).json()["entries"]
        assert len(entries) >= 2
        assert all(e["action"] == "delegation.denied" and not e["allowed"] for e in entries[:2])


MALFORMED = [
    {"type": "user.audio_pcm", "pcm_b64": "QUJD"},  # 3 bytes: odd-length PCM16
    {"type": "user.audio_pcm", "pcm_b64": "!!!notbase64"},
    {"type": "task.delegate", "goal": "g", "mode": "superuser"},
    {"type": "task.approve", "task_id": "x", "expected_revision": "abc"},
    {"type": "user.audio_wav", "wav_b64": "QUJDRA=="},
    ["not", "an", "object"],
]


@pytest.mark.parametrize("payload", MALFORMED)
def test_malformed_ws_message_does_not_kill_session_or_cancel_tasks(auth_client, payload) -> None:
    with auth_client.websocket_connect("/ws", headers=auth_client.ws_headers) as ws:
        ws.receive_json()
        ws.send_json(
            {
                "type": "task.delegate",
                "goal": "g",
                "workspace_path": auth_client.proj,
                "mode": "read_write",
                "allow_write_file": True,
            }
        )
        tid = _drain_until(ws, "task.approval_required")["task_id"]
        ws.send_json(payload)
        _drain_until(ws, "runtime.error", n=5)
        ws.send_json({"type": "user.interrupt"})
        _drain_until(ws, "user.interrupt", n=10)
        assert auth_client.app_state.runtime.get_task(tid).state.value == "awaiting_approval"


def test_sessions_released_after_disconnect_authenticated(auth_client) -> None:
    for _ in range(10):
        with auth_client.websocket_connect("/ws", headers=auth_client.ws_headers) as ws:
            ws.receive_json()
    time.sleep(0.15)
    health = auth_client.get("/api/health", headers=auth_client.api_headers).json()
    assert health["runtime"]["active_sessions"] == 0


def test_cross_session_control_denial_is_audited_authenticated(auth_client) -> None:
    with (
        auth_client.websocket_connect("/ws", headers=auth_client.ws_headers) as ws_a,
        auth_client.websocket_connect("/ws", headers=auth_client.ws_headers) as ws_b,
    ):
        ws_a.receive_json()
        sid_b = ws_b.receive_json()["session_id"]
        ws_a.send_json(
            {
                "type": "task.delegate",
                "goal": "g",
                "workspace_path": auth_client.proj,
                "mode": "read_write",
                "allow_write_file": True,
            }
        )
        tid = _drain_until(ws_a, "task.approval_required")["task_id"]
        ws_b.send_json({"type": "task.approve", "task_id": tid})
        _drain_until(ws_b, "permission.denied")
        time.sleep(0.15)
        entries = auth_client.get(
            "/api/audit", params={"session_id": sid_b}, headers=auth_client.api_headers
        ).json()["entries"]
        assert any("denied" in e["action"] for e in entries)


@pytest.mark.asyncio
async def test_read_file_fifo_returns_immediately_without_hanging(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    os.mkfifo(proj / "pipe.log")
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    task = TaskRecord(
        session_id="s1",
        goal="g",
        workspace_path=str(proj),
        permissions=TaskPermissions(workspace_root=str(proj), mode=PermissionMode.READ_ONLY),
    )
    t0 = time.perf_counter()
    res = await asyncio.wait_for(tools.execute(task, "read_file", {"path": "pipe.log"}), timeout=1.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert "non-regular file" in res.output.lower()


def test_audit_log_hash_chain_integrity(tmp_path: Path) -> None:
    perms = PermissionEngine(tmp_path)
    e1 = perms.audit_event(session_id="s1", action="a1", allowed=True, reason="r1")
    e2 = perms.audit_event(session_id="s1", action="a2", allowed=False, reason="r2")
    assert len(e1.entry_hash) == 64
    assert e2.prev_hash == e1.entry_hash
    assert e2.entry_hash != e1.entry_hash


def test_generated_token_file_enforces_0600_and_isolates_ports(tmp_path: Path) -> None:
    import stat
    from synvello.server.app import _write_generated_token_file

    # Pre-create a world-readable token file for port 8081 to verify fchmod tightens it to 0600
    pre = tmp_path / ".auth_token.8081"
    pre.write_text("old-token\n")
    os.chmod(pre, 0o644)

    cfg1 = SynvelloConfig(port=8081, db_path=tmp_path / "a.db", auth_token="tok-8081")
    cfg2 = SynvelloConfig(port=8082, db_path=tmp_path / "b.db", auth_token="tok-8082")

    f1 = _write_generated_token_file(cfg1)
    f2 = _write_generated_token_file(cfg2)

    assert f1 != f2
    assert f1.read_text().strip() == "tok-8081"
    assert f2.read_text().strip() == "tok-8082"
    assert stat.S_IMODE(os.stat(f1).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(f2).st_mode) == 0o600
