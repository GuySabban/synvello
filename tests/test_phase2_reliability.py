"""Phase 2 reliability regression tests: empty-gen errors, grounding guard, block trim, validate_syntax."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from synvello.agents.deterministic import DeterministicAgentBackend
from synvello.agents.tools import ScopedToolExecutor
from synvello.config import SynvelloConfig
from synvello.core.runtime import SynvelloRuntime
from synvello.events.types import EventType, PermissionMode, TaskPermissions, TaskRecord
from synvello.models.cascaded_engine import CascadedInteractionEngine, is_ungrounded_when_no_tasks
from synvello.permissions.engine import PermissionEngine


class _EmptyLLM:
    async def stream_chat_complete(self, messages, cancel_event=None, **kw):
        if False:
            yield ""

    async def health_check(self):
        return {"ok": True}


class _HallucinatingLLM:
    async def stream_chat_complete(self, messages, cancel_event=None, **kw):
        yield "A background task is running to check your config file now."

    async def health_check(self):
        return {"ok": True}


@pytest.mark.asyncio
async def test_empty_foreground_generation_emits_explicit_error_and_fallback(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    cfg = SynvelloConfig(workspace_root=tmp_path, db_path=tmp_path / "t.db", speech_enabled=False)
    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    engine = CascadedInteractionEngine(_EmptyLLM())  # type: ignore[arg-type]
    rt = SynvelloRuntime(cfg, engine, DeterministicAgentBackend(tools), perms)
    await rt.start()
    ctx = await rt.create_session()
    events = []

    async def sink(ev):
        events.append(ev)

    rt.subscribe(ctx.session_id, sink)
    await rt.handle_user_message(ctx.session_id, "What is a mutex?")
    await asyncio.sleep(0.15)
    await rt.stop()

    error_events = [e for e in events if e.type == EventType.ERROR]
    done_events = [e for e in events if e.type == EventType.ASSISTANT_TEXT_DONE]
    assert error_events, "Expected explicit runtime.error on empty generation"
    assert done_events and done_events[0].payload["text"].strip(), "Expected non-empty fallback text"


@pytest.mark.asyncio
async def test_grounding_guard_replaces_ungrounded_claim_when_no_tasks_exist() -> None:
    assert is_ungrounded_when_no_tasks("A background task is running to check it now.")
    assert is_ungrounded_when_no_tasks("Deleting temporary files from your project folder now.")
    assert is_ungrounded_when_no_tasks("That's correct. The root cause was an incorrect database password.")
    assert not is_ungrounded_when_no_tasks("A mutex is a mutual exclusion lock used to synchronize threads.")

    engine = CascadedInteractionEngine(_HallucinatingLLM())  # type: ignore[arg-type]
    await engine.start_session("s1", "concise")
    out = []
    async for delta in engine.generate_response_stream(
        "s1",
        "Did you look at my config file yet?",
        generation_id=1,
        task_context=["NO_TASKS: No background tasks exist and no findings exist."],
    ):
        out.append(delta)
    reply = "".join(out)
    assert "not inspected" in reply.lower()
    assert "background task is running" not in reply.lower()


def test_blockwise_history_trim_preserves_prefix_between_trims() -> None:
    engine = CascadedInteractionEngine(_EmptyLLM())  # type: ignore[arg-type]
    asyncio.run(engine.start_session("s1", "concise"))
    st = engine._sessions["s1"]
    for i in range(16):  # 32 messages -> at cap, no trim yet
        st.history.append({"role": "user", "content": f"u{i}"})
        st.history.append({"role": "assistant", "content": f"a{i}"})
        engine._trim_history_blockwise(st)
    assert len(st.history) == 32
    assert st.history[0]["content"] == "u0"

    # Next turn pushes to 34 -> drops oldest block of 16, leaving 18 messages starting at u8
    st.history.append({"role": "user", "content": "u16"})
    st.history.append({"role": "assistant", "content": "a16"})
    engine._trim_history_blockwise(st)
    assert len(st.history) == 18
    assert st.history[0]["content"] == "u8"

    # Subsequent turns keep prefix u8 completely stable for 7 more turns!
    st.history.append({"role": "user", "content": "u17"})
    st.history.append({"role": "assistant", "content": "a17"})
    engine._trim_history_blockwise(st)
    assert st.history[0]["content"] == "u8"


@pytest.mark.asyncio
async def test_validate_syntax_detects_trailing_comma_and_valid_files(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "bad.json").write_text('{\n  "port": 8080,\n}\n')
    (proj / "good.json").write_text('{"port": 8080}\n')
    (proj / "bad.py").write_text("def broken(:\n    pass\n")

    perms = PermissionEngine(tmp_path)
    tools = ScopedToolExecutor(perms)
    task = TaskRecord(
        session_id="s1",
        goal="check syntax",
        workspace_path=str(proj),
        permissions=TaskPermissions(workspace_root=str(proj), mode=PermissionMode.READ_ONLY),
    )

    r_bad = await tools.execute(task, "validate_syntax", {"path": "bad.json"})
    assert r_bad.allowed and "INVALID JSON" in r_bad.output and "trailing comma" in r_bad.output.lower()

    r_good = await tools.execute(task, "validate_syntax", {"path": "good.json"})
    assert r_good.allowed and "VALID JSON" in r_good.output

    r_py = await tools.execute(task, "validate_syntax", {"path": "bad.py"})
    assert r_py.allowed and "INVALID PYTHON" in r_py.output


def test_router_abort_ordinals_and_multisentence_question_delegation(tmp_path: Path) -> None:
    """Router must honor 'Abort the first task' / 'Please abort.', ignore 'What does abort mean?', and delegate multi-sentence question+command."""
    from synvello.core.router import classify_intent

    proj = tmp_path / "fixture_app"
    proj.mkdir()
    (proj / "app.log").write_text("ERROR boom\n")

    t1 = TaskRecord(
        session_id="s1",
        goal="check config",
        workspace_path=str(proj),
        permissions=TaskPermissions(workspace_root=str(proj), mode=PermissionMode.READ_ONLY),
    )
    t2 = TaskRecord(
        session_id="s1",
        goal="check logs",
        workspace_path=str(proj),
        permissions=TaskPermissions(workspace_root=str(proj), mode=PermissionMode.READ_ONLY),
    )

    d1 = classify_intent("Abort the first task", [t1, t2], tmp_path)
    assert d1.intent == "cancel" and d1.target_task_id == t1.task_id

    d2 = classify_intent("Please abort.", [t1], tmp_path)
    assert d2.intent == "cancel" and d2.target_task_id == t1.task_id

    d3 = classify_intent("What does abort mean?", [t1], tmp_path)
    assert d3.intent == "none"

    d4 = classify_intent("What is causing this error? Please check the logs.", [], tmp_path)
    assert d4.intent == "delegate"
