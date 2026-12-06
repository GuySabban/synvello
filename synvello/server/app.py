"""FastAPI + WebSocket server connecting SynvelloRuntime, speech pipeline, and browser UI."""

from __future__ import annotations

import asyncio
import base64
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from synvello.agents.scoped_llm_agent import ScopedToolAgentBackend
from synvello.agents.tools import ScopedToolExecutor
from synvello.audio.stt import FasterWhisperSTT
from synvello.audio.tts import PiperStreamingTTS
from synvello.audio.vad import EnergyVAD
from synvello.config import SynvelloConfig
from synvello.core.runtime import SynvelloRuntime
from synvello.events.types import EventType, PermissionMode, RuntimeEvent
from synvello.memory.store import MemoryStore
from synvello.models.cascaded_engine import CascadedInteractionEngine
from synvello.models.llm_client import OpenAICompatibleLLMClient
from synvello.permissions.engine import PermissionEngine

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


class DelegateRequest(BaseModel):
    session_id: str
    goal: str
    workspace_path: str
    mode: PermissionMode = PermissionMode.READ_ONLY
    allow_write_file: bool = False
    allow_run_command: bool = False


class SteerRequest(BaseModel):
    instructions: str
    downgrade_read_only: bool = False
    restart: bool = False


class PersonaRequest(BaseModel):
    persona: str


class AppState:
    def __init__(self, config: SynvelloConfig) -> None:
        self.config = config
        self.fg_llm = OpenAICompatibleLLMClient(config.foreground_llm)
        self.bg_llm = OpenAICompatibleLLMClient(config.background_llm)
        self.memory = MemoryStore(config.db_path)
        self.permissions = PermissionEngine(config.workspace_root)
        self.tools = ScopedToolExecutor(self.permissions)
        self.agent = ScopedToolAgentBackend(self.bg_llm, self.tools, max_steps=config.max_agent_steps)
        self.engine = CascadedInteractionEngine(self.fg_llm, speech_enabled=config.speech_enabled)
        self.runtime = SynvelloRuntime(
            config=config,
            interaction_engine=self.engine,
            agent_backend=self.agent,
            permission_engine=self.permissions,
            memory_store=self.memory,
        )
        self.permissions._audit_callback = self.runtime.persist_audit_entry
        self.stt = FasterWhisperSTT(
            model_name=config.stt_model,
            device=config.stt_device,
            compute_type=config.stt_compute_type,
        )
        self.tts = PiperStreamingTTS(voice_name=config.tts_voice)


def create_app(config: SynvelloConfig | None = None) -> FastAPI:
    cfg = config or SynvelloConfig()
    state = AppState(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await state.runtime.start()
        yield
        await state.runtime.stop()
        await state.fg_llm.close()
        await state.bg_llm.close()

    app = FastAPI(title="Synvello Runtime", version="0.1.0", lifespan=lifespan)
    app.state.synvello = state

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def index():
        index_html = FRONTEND_DIR / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        return {"service": "synvello", "status": "ok"}

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        engine_health = await state.engine.health()
        bg_health = await state.bg_llm.health_check()
        return {
            "status": "ok",
            "capabilities": state.engine.capabilities().model_dump(),
            "engine": engine_health,
            "background_llm": bg_health,
            "agent_backend": state.agent.label,
            "stt": state.stt.status(),
            "tts": state.tts.status(),
            "workspace_root": str(cfg.workspace_root),
            "fixtures": _list_fixtures(cfg.workspace_root),
            "runtime": state.runtime.get_metrics(),
        }

    @app.get("/api/tasks")
    async def list_tasks(session_id: str | None = None) -> dict[str, Any]:
        tasks = [t.model_dump() for t in state.runtime.list_tasks(session_id)]
        return {"tasks": tasks}

    @app.post("/api/tasks")
    async def create_task(req: DelegateRequest) -> dict[str, Any]:
        try:
            task = await state.runtime.delegate_task(
                session_id=req.session_id,
                goal=req.goal,
                workspace_path=req.workspace_path,
                mode=req.mode,
                allow_write_file=req.allow_write_file,
                allow_run_command=req.allow_run_command,
            )
            return {"task": task.model_dump()}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/approve")
    async def approve_task(
        task_id: str, session_id: str, expected_revision: int | None = None
    ) -> dict[str, Any]:
        try:
            existing = state.runtime.get_task(task_id)
            if existing.session_id != session_id:
                raise HTTPException(status_code=403, detail="Task belongs to another session")
            task = await state.runtime.approve_task(task_id, expected_revision=expected_revision)
            return {"task": task.model_dump()}
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/steer")
    async def steer_task(task_id: str, session_id: str, req: SteerRequest) -> dict[str, Any]:
        try:
            existing = state.runtime.get_task(task_id)
            if existing.session_id != session_id:
                raise HTTPException(status_code=403, detail="Task belongs to another session")
            ok, msg = await state.runtime.steer_task(
                task_id,
                req.instructions,
                downgrade_read_only=req.downgrade_read_only,
                restart=req.restart,
            )
            return {"accepted": ok, "message": msg, "task": state.runtime.get_task(task_id).model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str, session_id: str) -> dict[str, Any]:
        try:
            existing = state.runtime.get_task(task_id)
            if existing.session_id != session_id:
                raise HTTPException(status_code=403, detail="Task belongs to another session")
            ok, ack_ms = await state.runtime.cancel_task(task_id)
            return {"cancelled": ok, "cancel_ack_ms": round(ack_ms, 3)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/audit")
    async def audit_log(session_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        entries = await state.memory.list_audit(session_id=session_id, limit=limit)
        if not entries:
            raw_entries = state.permissions.audit_log
            if session_id is not None:
                raw_entries = [e for e in raw_entries if e.session_id == session_id]
            entries = [e.model_dump() for e in raw_entries[-limit:]][::-1]
        return {"entries": entries}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if origin:
            parsed_origin = urlparse(origin)
            raw_host = ws.headers.get("host") or ""
            host_header = (urlparse(f"http://{raw_host}").hostname or "").lower()
            origin_host = (parsed_origin.hostname or "").lower()
            allowed_hosts = {"127.0.0.1", "localhost", "::1"}
            if host_header:
                allowed_hosts.add(host_header)
            if origin_host not in allowed_hosts:
                await ws.close(code=1008, reason="Cross-origin WebSocket rejected")
                return
        await ws.accept()
        ctx = await state.runtime.create_session()
        sid = ctx.session_id
        send_lock = asyncio.Lock()
        tts_buffers: dict[int, str] = {}
        tts_cancel_events: dict[int, asyncio.Event] = {}
        vad = EnergyVAD(sample_rate=16000)
        pcm_buffer = bytearray()
        max_pcm_buffer_bytes = 16000 * 2 * 30  # 30s cap at 16 kHz PCM16
        speech_enabled = cfg.speech_enabled

        async def ws_send(payload: dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_json(payload)

        async def synthesize_and_send(text: str, gen_id: int, epoch: int) -> None:
            if not speech_enabled or not text.strip():
                return
            cancel_ev = tts_cancel_events.setdefault(gen_id, asyncio.Event())
            if cancel_ev.is_set() or ctx.conversation_epoch != epoch:
                return
            try:
                chunk = await state.tts.synthesize_text(text)
                if cancel_ev.is_set() or ctx.conversation_epoch != epoch:
                    return
                await ws_send(
                    {
                        "type": EventType.ASSISTANT_AUDIO_CHUNK.value,
                        "session_id": sid,
                        "conversation_epoch": epoch,
                        "generation_id": gen_id,
                        "payload": {
                            "text": chunk.text,
                            "sample_rate": chunk.sample_rate,
                            "audio_duration_s": chunk.audio_duration_s,
                            "synthesis_ms": chunk.synthesis_ms,
                            "rtf": chunk.rtf,
                            "wav_b64": base64.b64encode(chunk.wav_bytes).decode("ascii"),
                        },
                    }
                )
            except Exception as exc:
                await ws_send(
                    {
                        "type": EventType.ERROR.value,
                        "session_id": sid,
                        "conversation_epoch": epoch,
                        "generation_id": gen_id,
                        "payload": {"source": "tts", "error": str(exc)},
                    }
                )

        async def on_runtime_event(event: RuntimeEvent) -> None:
            await ws_send(event.model_dump())

            if event.type == EventType.ASSISTANT_GENERATION_CANCELLED and event.generation_id is not None:
                ev = tts_cancel_events.get(event.generation_id)
                if ev is not None:
                    ev.set()
                tts_buffers.pop(event.generation_id, None)

            elif event.type == EventType.ASSISTANT_TEXT_DELTA and event.generation_id is not None and speech_enabled:
                gid = event.generation_id
                buf = tts_buffers.get(gid, "") + str(event.payload.get("delta", ""))
                if SENTENCE_END_RE.search(buf) and len(buf.strip()) >= 12:
                    tts_buffers[gid] = ""
                    asyncio.create_task(synthesize_and_send(buf, gid, event.conversation_epoch))
                else:
                    tts_buffers[gid] = buf

            elif event.type == EventType.ASSISTANT_TEXT_DONE and event.generation_id is not None and speech_enabled:
                gid = event.generation_id
                rem = tts_buffers.pop(gid, "").strip()
                if rem:
                    asyncio.create_task(synthesize_and_send(rem, gid, event.conversation_epoch))

            elif event.type == EventType.TASK_RESULT_DELIVERED and speech_enabled:
                summary = str(event.payload.get("summary", "")).strip()
                if summary:
                    ctx.generation_id += 1
                    gid = ctx.generation_id
                    asyncio.create_task(synthesize_and_send(summary, gid, ctx.conversation_epoch))

        state.runtime.subscribe(sid, on_runtime_event)
        await ws_send(
            {
                "type": "session.ready",
                "session_id": sid,
                "conversation_epoch": ctx.conversation_epoch,
                "payload": {
                    "capabilities": state.engine.capabilities().model_dump(),
                    "fixtures": _list_fixtures(cfg.workspace_root),
                    "agent_backend": state.agent.label,
                    "speech_enabled": speech_enabled,
                },
            }
        )

        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get("type")

                if mtype == "user.text":
                    text = str(msg.get("text", "")).strip()
                    workspace = msg.get("workspace_path")
                    await state.runtime.handle_user_message(sid, text, workspace_hint=workspace)

                elif mtype == "user.audio_wav":
                    t_rx = time.perf_counter()
                    wav_b64 = msg.get("wav_b64", "")
                    workspace = msg.get("workspace_path")
                    wav_bytes = base64.b64decode(wav_b64)
                    # Trigger barge-in immediately on incoming speech
                    await state.runtime.set_user_speaking(sid, True)
                    stt_res = await state.stt.transcribe_wav_bytes(wav_bytes)
                    await state.runtime.set_user_speaking(sid, False)
                    await ws_send(
                        {
                            "type": EventType.DIAGNOSTICS.value,
                            "session_id": sid,
                            "conversation_epoch": ctx.conversation_epoch,
                            "payload": {
                                "stt_mode": "buffered_utterance",
                                "stt_inference_ms": stt_res.inference_ms,
                                "stt_rtf": stt_res.rtf,
                                "audio_duration_s": stt_res.audio_duration_s,
                                "stt_total_ms": round((time.perf_counter() - t_rx) * 1000.0, 2),
                            },
                        }
                    )
                    if stt_res.text:
                        await state.runtime.handle_user_message(sid, stt_res.text, workspace_hint=workspace)

                elif mtype == "user.audio_pcm":
                    pcm_bytes = base64.b64decode(msg.get("pcm_b64", ""))
                    started, ended = vad.process_pcm16(pcm_bytes)
                    if started:
                        pcm_buffer.clear()
                        await state.runtime.set_user_speaking(sid, True)
                    overflow = b""
                    if vad.in_speech or started:
                        remaining = max_pcm_buffer_bytes - len(pcm_buffer)
                        if remaining > 0:
                            pcm_buffer.extend(pcm_bytes[:remaining])
                            overflow = pcm_bytes[remaining:]
                        else:
                            overflow = pcm_bytes
                        if len(pcm_buffer) >= max_pcm_buffer_bytes:
                            ended = True
                            vad.reset()
                    if ended and pcm_buffer:
                        raw = bytes(pcm_buffer)
                        pcm_buffer.clear()
                        if overflow:
                            pcm_buffer.extend(overflow[:max_pcm_buffer_bytes])
                        await state.runtime.set_user_speaking(sid, False)
                        stt_res = await state.stt.transcribe_pcm16(raw, sample_rate=16000)
                        if stt_res.text:
                            await state.runtime.handle_user_message(
                                sid, stt_res.text, workspace_hint=msg.get("workspace_path")
                            )

                elif mtype == "user.interrupt":
                    for ev in tts_cancel_events.values():
                        ev.set()
                    await state.runtime.interrupt_generation(sid, reason="client_interrupt_button")

                elif mtype == "task.delegate":
                    try:
                        await state.runtime.delegate_task(
                            session_id=sid,
                            goal=str(msg.get("goal", "Inspect project startup failure")),
                            workspace_path=str(msg.get("workspace_path", cfg.workspace_root)),
                            mode=PermissionMode(msg.get("mode", "read_only")),
                            allow_write_file=bool(msg.get("allow_write_file", False)),
                            allow_run_command=bool(msg.get("allow_run_command", False)),
                        )
                    except PermissionError as exc:
                        await ws_send(
                            {
                                "type": EventType.PERMISSION_DENIED.value,
                                "session_id": sid,
                                "conversation_epoch": ctx.conversation_epoch,
                                "payload": {"reason": str(exc)},
                            }
                        )

                elif mtype in {"task.steer", "task.cancel", "task.approve"}:
                    target_id = str(msg.get("task_id", ""))
                    try:
                        target_task = state.runtime.get_task(target_id)
                    except KeyError:
                        await ws_send(
                            {
                                "type": EventType.RUNTIME_ERROR.value,
                                "session_id": sid,
                                "conversation_epoch": ctx.conversation_epoch,
                                "payload": {"source": mtype, "error": f"Unknown task: {target_id}"},
                            }
                        )
                        continue
                    if target_task.session_id != sid:
                        await ws_send(
                            {
                                "type": EventType.PERMISSION_DENIED.value,
                                "session_id": sid,
                                "conversation_epoch": ctx.conversation_epoch,
                                "payload": {"reason": "Cannot control a task belonging to another session"},
                            }
                        )
                        continue
                    if mtype == "task.steer":
                        await state.runtime.steer_task(
                            target_id,
                            str(msg.get("instructions", "")),
                            downgrade_read_only=bool(msg.get("downgrade_read_only", False)),
                            restart=bool(msg.get("restart", False)),
                        )
                    elif mtype == "task.cancel":
                        await state.runtime.cancel_task(target_id)
                    elif mtype == "task.approve":
                        raw_rev = msg.get("expected_revision")
                        exp_rev = int(raw_rev) if raw_rev is not None else None
                        try:
                            await state.runtime.approve_task(target_id, expected_revision=exp_rev)
                        except PermissionError:
                            # Runtime already emitted permission.denied and logged audit entry
                            pass

                elif mtype == "runtime.emergency_stop":
                    for ev in tts_cancel_events.values():
                        ev.set()
                    await state.runtime.emergency_stop(sid)

                elif mtype == "config.speech":
                    speech_enabled = bool(msg.get("enabled", True))

        except WebSocketDisconnect:
            pass
        finally:
            state.runtime.unsubscribe(sid, on_runtime_event)
            for ev in tts_cancel_events.values():
                ev.set()
            await state.runtime.emergency_stop(sid)

    return app


def _list_fixtures(root: Path) -> list[dict[str, str]]:
    if not root.exists() or not root.is_dir():
        return []
    return [
        {"name": p.name, "path": str(p.resolve())}
        for p in sorted(root.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]


def main() -> None:
    cfg = SynvelloConfig()
    uvicorn.run(
        create_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
