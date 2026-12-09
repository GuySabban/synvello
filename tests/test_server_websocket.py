"""Integration tests for FastAPI HTTP endpoints, browser UI serving, and WebSocket protocol."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from synvello.config import SynvelloConfig
from synvello.server.app import create_app


def _auth_headers(cfg: SynvelloConfig) -> dict[str, str]:
    return {
        "origin": f"http://127.0.0.1:{cfg.port}",
        "authorization": f"Bearer {cfg.auth_token}",
    }


def test_http_health_and_frontend_served(tmp_path: Path) -> None:
    fixtures_root = tmp_path / "workspace"
    fixtures_root.mkdir()
    (fixtures_root / "sample_app").mkdir()
    cfg = SynvelloConfig(
        workspace_root=fixtures_root,
        db_path=tmp_path / "synvello.db",
    )
    app = create_app(cfg)
    headers = {"authorization": f"Bearer {cfg.auth_token}"}
    with TestClient(app) as client:
        resp_root = client.get("/")
        assert resp_root.status_code == 200
        assert "Synvello" in resp_root.text
        assert "cascaded approximation" in resp_root.text
        assert "content-security-policy" in {k.lower() for k in resp_root.headers}

        # Unauthenticated API must be rejected
        assert client.get("/api/health").status_code == 401

        resp_health = client.get("/api/health", headers=headers)
        assert resp_health.status_code == 200
        data = resp_health.json()
        assert data["capabilities"]["native_full_duplex_speech"] is False
        assert data["capabilities"]["simulated_cascaded_duplex"] is True

        resp_tasks = client.get("/api/tasks", params={"session_id": "sess-test"}, headers=headers)
        assert resp_tasks.status_code == 200
        assert resp_tasks.json()["tasks"] == []

        resp_audit = client.get("/api/audit", params={"session_id": "sess-test"}, headers=headers)
        assert resp_audit.status_code == 200


def test_websocket_lifecycle_delegate_cancel_and_emergency_stop(tmp_path: Path) -> None:
    fixtures_root = tmp_path / "workspace"
    project = fixtures_root / "demo_proj"
    project.mkdir(parents=True)
    cfg = SynvelloConfig(
        workspace_root=fixtures_root,
        db_path=tmp_path / "synvello.db",
    )
    app = create_app(cfg)
    with TestClient(app) as client, client.websocket_connect("/ws", headers=_auth_headers(cfg)) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session.ready"
        assert ready["payload"]["capabilities"]["native_full_duplex_speech"] is False

        # Delegate a write task -> must require approval first
        ws.send_json(
            {
                "type": "task.delegate",
                "goal": "Prepare a fix",
                "workspace_path": str(project),
                "mode": "read_write",
                "allow_write_file": True,
            }
        )
        seen_types = []
        task_id = None
        for _ in range(5):
            ev = ws.receive_json()
            seen_types.append(ev["type"])
            if ev.get("task_id"):
                task_id = ev["task_id"]
            if ev["type"] == "task.approval_required":
                break
        assert "task.approval_required" in seen_types
        assert task_id is not None

        # Cancel the awaiting task
        ws.send_json({"type": "task.cancel", "task_id": task_id})
        ev_cancel = ws.receive_json()
        assert ev_cancel["type"] == "task.cancelled"

        # Emergency stop emits interrupt (to flush playback) then emergency_stop
        ws.send_json({"type": "runtime.emergency_stop"})
        stop_types = [ws.receive_json()["type"], ws.receive_json()["type"]]
        assert "runtime.emergency_stop" in stop_types


def test_websocket_rejects_foreign_origin_and_cross_session_control(tmp_path: Path) -> None:
    import pytest
    from starlette.websockets import WebSocketDisconnect

    fixtures_root = tmp_path / "workspace"
    project = fixtures_root / "demo_proj"
    project.mkdir(parents=True)
    cfg = SynvelloConfig(workspace_root=fixtures_root, db_path=tmp_path / "synvello.db")
    app = create_app(cfg)
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}):
                pass

        with (
            client.websocket_connect("/ws", headers=_auth_headers(cfg)) as ws1,
            client.websocket_connect("/ws", headers=_auth_headers(cfg)) as ws2,
        ):
            ws1.receive_json()
            ws2.receive_json()
            ws1.send_json(
                {
                    "type": "task.delegate",
                    "goal": "Prepare a fix",
                    "workspace_path": str(project),
                    "mode": "read_write",
                    "allow_write_file": True,
                }
            )
            task_id = None
            for _ in range(5):
                ev = ws1.receive_json()
                if ev.get("task_id"):
                    task_id = ev["task_id"]
                if ev["type"] == "task.approval_required":
                    break
            assert task_id is not None

            # Cross-session approval attempt from ws2 must be denied
            ws2.send_json({"type": "task.approve", "task_id": task_id})
            ws2_types = []
            for _ in range(3):
                ev = ws2.receive_json()
                ws2_types.append(ev["type"])
                if ev["type"] == "permission.denied":
                    break
            assert "permission.denied" in ws2_types

            # Same-session steer with restart=True must NOT bypass awaiting_approval
            ws1.send_json({"type": "task.steer", "task_id": task_id, "instructions": "focus on env", "restart": True})
            ev_steer = ws1.receive_json()
            assert ev_steer["type"] == "task.steered"
            assert ev_steer["payload"]["steer_mode"] == "updated_awaiting_approval"

            # Downgrading a pending-approval write task to read_only must invalidate approval,
            # increment revision, enqueue read-only execution, and reject stale approvals
            rev_before = ev_steer["payload"]["task"]["revision"]
            ws1.send_json(
                {
                    "type": "task.steer",
                    "task_id": task_id,
                    "instructions": "Don't modify anything. Read-only.",
                    "downgrade_read_only": True,
                    "restart": False,
                }
            )
            seen_steered = None
            for _ in range(8):
                ev = ws1.receive_json()
                if ev["type"] == "task.steered":
                    seen_steered = ev
                    break
            assert seen_steered is not None
            assert seen_steered["payload"]["steer_mode"] == "downgraded_and_enqueued_read_only"
            assert seen_steered["payload"]["task"]["revision"] == rev_before + 1
            assert seen_steered["payload"]["task"]["permissions"]["mode"] == "read_only"
            assert seen_steered["payload"]["task"]["state"] != "awaiting_approval"

            # Stale approval request with old revision (or any approval now) must be rejected
            ws1.send_json({"type": "task.approve", "task_id": task_id, "expected_revision": rev_before})
            got_denied = False
            for _ in range(8):
                ev = ws1.receive_json()
                if ev["type"] == "permission.denied" and "Stale approval rejected" in ev["payload"].get("reason", ""):
                    got_denied = True
                    break
            assert got_denied is True
