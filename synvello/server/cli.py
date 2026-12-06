"""Minimal terminal interface for Synvello text vertical slice (v2.1 §1)."""

from __future__ import annotations

import asyncio
import sys

from synvello.agents.scoped_llm_agent import ScopedToolAgentBackend
from synvello.agents.tools import ScopedToolExecutor
from synvello.config import SynvelloConfig
from synvello.core.runtime import SynvelloRuntime
from synvello.events.types import EventType, RuntimeEvent
from synvello.memory.store import MemoryStore
from synvello.models.cascaded_engine import CascadedInteractionEngine
from synvello.models.llm_client import OpenAICompatibleLLMClient
from synvello.permissions.engine import PermissionEngine


async def run_cli() -> None:
    cfg = SynvelloConfig()
    fg_llm = OpenAICompatibleLLMClient(cfg.foreground_llm)
    bg_llm = OpenAICompatibleLLMClient(cfg.background_llm)
    memory = MemoryStore(cfg.db_path)
    perms = PermissionEngine(cfg.workspace_root)
    tools = ScopedToolExecutor(perms)
    agent = ScopedToolAgentBackend(bg_llm, tools, max_steps=cfg.max_agent_steps)
    engine = CascadedInteractionEngine(fg_llm, speech_enabled=False)
    runtime = SynvelloRuntime(cfg, engine, agent, perms, memory)
    perms._audit_callback = runtime.persist_audit_entry

    await runtime.start()
    ctx = await runtime.create_session()

    async def on_event(ev: RuntimeEvent) -> None:
        if ev.type == EventType.ASSISTANT_TEXT_DELTA:
            sys.stdout.write(ev.payload.get("delta", ""))
            sys.stdout.flush()
        elif ev.type == EventType.ASSISTANT_TEXT_DONE:
            print()
        elif ev.type in {
            EventType.TASK_CREATED,
            EventType.TASK_UPDATED,
            EventType.TASK_STEERED,
            EventType.TASK_CANCELLED,
            EventType.TASK_RESULT_DELIVERED,
            EventType.PERMISSION_CHANGED,
            EventType.ERROR,
        }:
            print(f"\n[{ev.type.value}] task={ev.task_id} rev={ev.task_revision} {ev.payload.get('progress') or ev.payload.get('summary') or ev.payload.get('error') or ''}")

    runtime.subscribe(ctx.session_id, on_event)
    print(f"Synvello CLI ({engine.capabilities().engine_label}) | session={ctx.session_id}")
    print("Type a message, or /status, /stop, /quit")

    try:
        while True:
            line = await asyncio.to_thread(input, "\nyou> ")
            cmd = line.strip()
            if not cmd:
                continue
            if cmd == "/quit":
                break
            if cmd == "/stop":
                await runtime.emergency_stop(ctx.session_id)
                continue
            if cmd == "/status":
                for t in runtime.list_tasks(ctx.session_id):
                    print(f"  {t.task_id} rev={t.revision} {t.state.value} mode={t.permissions.mode.value} — {t.progress}")
                continue
            await runtime.handle_user_message(ctx.session_id, cmd)
    finally:
        await runtime.stop()
        await fg_llm.close()
        await bg_llm.close()


def main() -> None:
    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
