"""FastAPI + WebSocket server connecting SynvelloRuntime, speech pipeline, and browser UI."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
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
CLAUSE_END_RE = re.compile(r"[,;:](?:\s|$)")
AUTH_COOKIE_NAME = "synvello_token"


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
        self.permissions = PermissionEngine(
            config.workspace_root,
            allow_command_execution=config.allow_command_execution,
        )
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


def _allowed_origins_for(cfg: SynvelloConfig) -> set[str]:
    port = cfg.port
    origins = {
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        f"http://[::1]:{port}",
    }
    if cfg.host not in {"0.0.0.0", "::", ""}:
        origins.add(f"http://{cfg.host}:{port}")
    for extra in cfg.allowed_origins:
        origins.add(extra.rstrip("/"))
    return origins


def _allowed_hosts_for(cfg: SynvelloConfig) -> set[str]:
    hosts = {"127.0.0.1", "localhost", "::1", "testserver"}
    if cfg.host not in {"0.0.0.0", "::", ""}:
        hosts.add(cfg.host.lower())
    return hosts


def _token_matches(candidate: str | None, expected: str) -> bool:
    if not candidate or not expected:
        return False
    return hmac.compare_digest(candidate.strip(), expected)


def _extract_http_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    header_tok = request.headers.get("x-synvello-token")
    if header_tok:
        return header_tok.strip()
    query_tok = request.query_params.get("token")
    if query_tok:
        return query_tok.strip()
    cookie_tok = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    return None


def _extract_ws_token(ws: WebSocket) -> str | None:
    auth_header = ws.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    header_tok = ws.headers.get("x-synvello-token")
    if header_tok:
        return header_tok.strip()
    query_tok = ws.query_params.get("token")
    if query_tok:
        return query_tok.strip()
    cookie_tok = ws.cookies.get(AUTH_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    return None


def create_app(config: SynvelloConfig | None = None) -> FastAPI:
    cfg = config or SynvelloConfig()
    state = AppState(cfg)
    allowed_origins = _allowed_origins_for(cfg)
    allowed_hosts = _allowed_hosts_for(cfg)

    def require_auth(request: Request) -> None:
        if not _token_matches(_extract_http_token(request), cfg.auth_token):
            raise HTTPException(status_code=401, detail="Authentication required")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await state.runtime.start()
        yield
        await state.runtime.stop()
        await state.fg_llm.close()
        await state.bg_llm.close()

    app = FastAPI(title="Synvello Runtime", version="0.2.0", lifespan=lifespan)
    app.state.synvello = state

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "connect-src 'self' ws: wss:; "
            "media-src 'self' blob: data:; "
            "img-src 'self' data:; "
            "frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), geolocation=()"
        return response

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def index(request: Request):
        index_html = FRONTEND_DIR / "index.html"
        resp: Response
        if index_html.exists():
            resp = FileResponse(str(index_html))
        else:
            resp = Response(
                content=json.dumps({"service": "synvello", "status": "ok"}),
                media_type="application/json",
            )
        # Issue HttpOnly SameSite=Strict session cookie ONLY when the caller
        # already authenticated with the valid bearer/query token on an allowed host.
        raw_host = request.headers.get("host", "")
        host_only = (urlparse(f"http://{raw_host}").hostname or "").lower()
        if host_only in allowed_hosts and _token_matches(
            _extract_http_token(request), cfg.auth_token
        ):
            resp.set_cookie(
                key=AUTH_COOKIE_NAME,
                value=cfg.auth_token,
                httponly=True,
                samesite="strict",
            )
        return resp

    @app.get("/api/health", dependencies=[Depends(require_auth)])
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

    @app.get("/api/tasks", dependencies=[Depends(require_auth)])
    async def list_tasks(session_id: str = Query(..., min_length=1)) -> dict[str, Any]:
        clean_sid = session_id.strip()
        if not clean_sid:
            raise HTTPException(status_code=422, detail="session_id must be non-empty")
        tasks = [t.model_dump() for t in state.runtime.list_tasks(clean_sid)]
        return {"tasks": tasks}

    @app.post("/api/tasks", dependencies=[Depends(require_auth)])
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

    @app.post("/api/tasks/{task_id}/approve", dependencies=[Depends(require_auth)])
    async def approve_task(
        task_id: str, session_id: str, expected_revision: int | None = None
    ) -> dict[str, Any]:
        try:
            existing = state.runtime.get_task(task_id)
            if existing.session_id != session_id:
                state.permissions.audit_event(
                    session_id=session_id,
                    task_id=task_id,
                    action="permission.cross_session_denied",
                    allowed=False,
                    reason="REST approve_task denied: task belongs to another session",
                )
                raise HTTPException(status_code=403, detail="Task belongs to another session")
            task = await state.runtime.approve_task(task_id, expected_revision=expected_revision)
            return {"task": task.model_dump()}
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/tasks/{task_id}/steer", dependencies=[Depends(require_auth)])
    async def steer_task(task_id: str, session_id: str, req: SteerRequest) -> dict[str, Any]:
        try:
            existing = state.runtime.get_task(task_id)
            if existing.session_id != session_id:
                state.permissions.audit_event(
                    session_id=session_id,
                    task_id=task_id,
                    action="permission.cross_session_denied",
                    allowed=False,
                    reason="REST steer_task denied: task belongs to another session",
                )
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

    @app.post("/api/tasks/{task_id}/cancel", dependencies=[Depends(require_auth)])
    async def cancel_task(task_id: str, session_id: str) -> dict[str, Any]:
        try:
            existing = state.runtime.get_task(task_id)
            if existing.session_id != session_id:
                state.permissions.audit_event(
                    session_id=session_id,
                    task_id=task_id,
                    action="permission.cross_session_denied",
                    allowed=False,
                    reason="REST cancel_task denied: task belongs to another session",
                )
                raise HTTPException(status_code=403, detail="Task belongs to another session")
            ok, ack_ms = await state.runtime.cancel_task(task_id)
            return {"cancelled": ok, "cancel_ack_ms": round(ack_ms, 3)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/audit", dependencies=[Depends(require_auth)])
    async def audit_log(
        session_id: str = Query(..., min_length=1), limit: int = 50
    ) -> dict[str, Any]:
        clean_sid = session_id.strip()
        if not clean_sid:
            raise HTTPException(status_code=422, detail="session_id must be non-empty")
        entries = await state.memory.list_audit(session_id=clean_sid, limit=limit)
        if not entries:
            raw_entries = [e for e in state.permissions.audit_log if e.session_id == clean_sid]
            entries = [e.model_dump() for e in raw_entries[-limit:]][::-1]
        return {"entries": entries}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        # Strict Host, Origin, and Auth validation (SEC-02, SEC-03)
        raw_host = ws.headers.get("host") or ""
        host_header = (urlparse(f"http://{raw_host}").hostname or "").lower()
        origin = (ws.headers.get("origin") or "").strip().rstrip("/")
        if not origin or origin.lower() == "null":
            await ws.close(code=1008, reason="Missing or null Origin rejected")
            return
        if host_header and host_header not in allowed_hosts:
            await ws.close(code=1008, reason="Disallowed Host header rejected")
            return
        if origin not in allowed_origins:
            await ws.close(code=1008, reason="Cross-origin WebSocket rejected")
            return
        if not _token_matches(_extract_ws_token(ws), cfg.auth_token):
            await ws.close(code=1008, reason="Authentication required")
            return

        await ws.accept()
        ctx = await state.runtime.create_session()
        sid = ctx.session_id
        send_lock = asyncio.Lock()
        tts_buffers: dict[int, str] = {}
        tts_cancel_events: dict[int, asyncio.Event] = {}
        # Ordered per-session TTS synthesis queue (fixes COR-04 out-of-order audio)
        tts_queue: asyncio.Queue[tuple[str, int, int]] = asyncio.Queue()
        vad = EnergyVAD(sample_rate=16000)
        pcm_buffer = bytearray()
        max_pcm_buffer_bytes = 16000 * 2 * 30  # 30s cap at 16 kHz PCM16
        speech_enabled = cfg.speech_enabled

        async def ws_send(payload: dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_json(payload)

        async def _tts_worker() -> None:
            while True:
                text, gen_id, epoch = await tts_queue.get()
                try:
                    if not speech_enabled or not text.strip():
                        continue
                    cancel_ev = tts_cancel_events.setdefault(gen_id, asyncio.Event())
                    if cancel_ev.is_set() or ctx.conversation_epoch != epoch:
                        continue
                    chunk = await state.tts.synthesize_text(text)
                    if cancel_ev.is_set() or ctx.conversation_epoch != epoch:
                        continue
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
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    try:
                        await ws_send(
                            {
                                "type": EventType.ERROR.value,
                                "session_id": sid,
                                "conversation_epoch": epoch,
                                "generation_id": gen_id,
                                "payload": {"source": "tts", "error": str(exc)},
                            }
                        )
                    except Exception:
                        pass

        tts_worker_task = asyncio.create_task(_tts_worker())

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
                stripped = buf.strip()
                # Flush on sentence boundary (>= 8 chars) or clause boundary (>= 28 chars)
                # for lower first-audio latency while preserving strict FIFO ordering.
                if (SENTENCE_END_RE.search(buf) and len(stripped) >= 8) or (
                    CLAUSE_END_RE.search(buf) and len(stripped) >= 28
                ):
                    tts_buffers[gid] = ""
                    await tts_queue.put((stripped, gid, event.conversation_epoch))
                else:
                    tts_buffers[gid] = buf

            elif event.type == EventType.ASSISTANT_TEXT_DONE and event.generation_id is not None and speech_enabled:
                gid = event.generation_id
                rem = tts_buffers.pop(gid, "").strip()
                if rem:
                    await tts_queue.put((rem, gid, event.conversation_epoch))

            elif event.type == EventType.TASK_RESULT_DELIVERED and speech_enabled:
                summary = str(event.payload.get("summary", "")).strip()
                if summary:
                    ctx.generation_id += 1
                    gid = ctx.generation_id
                    await tts_queue.put((summary, gid, ctx.conversation_epoch))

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

        async def _send_ws_error(source: str, detail: str) -> None:
            await ws_send(
                {
                    "type": EventType.ERROR.value,
                    "session_id": sid,
                    "conversation_epoch": ctx.conversation_epoch,
                    "payload": {"source": source, "error": detail},
                }
            )

        async def _handle_pcm_bytes(pcm_bytes: bytes, workspace_hint: str | None = None) -> None:
            nonlocal pcm_buffer
            if len(pcm_bytes) == 0 or (len(pcm_bytes) % 2) != 0:
                await _send_ws_error("user.audio_pcm", "PCM16 frame must have a non-empty even byte length")
                return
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
                        sid, stt_res.text, workspace_hint=workspace_hint
                    )

        active_workspace_path: str | None = None

        try:
            while True:
                frame = await ws.receive()
                if frame.get("type") == "websocket.disconnect":
                    break

                # Binary WebSocket frames carry raw 16 kHz PCM16 audio (lower overhead than base64 JSON)
                if frame.get("bytes") is not None:
                    try:
                        await _handle_pcm_bytes(frame["bytes"], workspace_hint=active_workspace_path)
                    except Exception as exc:
                        await _send_ws_error("binary_audio", str(exc))
                    continue

                raw_text = frame.get("text")
                if raw_text is None:
                    continue

                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    await _send_ws_error("ws.parse", f"Invalid JSON: {exc}")
                    continue

                if not isinstance(msg, dict):
                    await _send_ws_error("ws.schema", "WebSocket message must be a JSON object")
                    continue

                mtype = msg.get("type")
                if not isinstance(mtype, str):
                    await _send_ws_error("ws.schema", "WebSocket message missing string 'type'")
                    continue

                if isinstance(msg.get("workspace_path"), str) and msg["workspace_path"].strip():
                    active_workspace_path = msg["workspace_path"].strip()

                try:
                    if mtype == "config.workspace":
                        ws_val = msg.get("workspace_path")
                        active_workspace_path = ws_val.strip() if isinstance(ws_val, str) and ws_val.strip() else None

                    elif mtype == "user.text":
                        text = str(msg.get("text", "")).strip()
                        workspace = msg.get("workspace_path") or active_workspace_path
                        await state.runtime.handle_user_message(sid, text, workspace_hint=workspace)

                    elif mtype == "user.audio_wav":
                        t_rx = time.perf_counter()
                        wav_b64 = msg.get("wav_b64", "")
                        if not isinstance(wav_b64, str) or not wav_b64:
                            await _send_ws_error("user.audio_wav", "Missing base64 wav_b64 payload")
                            continue
                        try:
                            wav_bytes = base64.b64decode(wav_b64, validate=True)
                        except (binascii.Error, ValueError) as exc:
                            await _send_ws_error("user.audio_wav", f"Invalid base64 WAV: {exc}")
                            continue
                        if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
                            await _send_ws_error("user.audio_wav", "Invalid WAV header")
                            continue
                        workspace = msg.get("workspace_path")
                        await state.runtime.set_user_speaking(sid, True)
                        try:
                            stt_res = await state.stt.transcribe_wav_bytes(wav_bytes)
                        finally:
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
                        pcm_b64 = msg.get("pcm_b64", "")
                        if not isinstance(pcm_b64, str) or not pcm_b64:
                            await _send_ws_error("user.audio_pcm", "Missing base64 pcm_b64 payload")
                            continue
                        try:
                            pcm_bytes = base64.b64decode(pcm_b64, validate=True)
                        except (binascii.Error, ValueError) as exc:
                            await _send_ws_error("user.audio_pcm", f"Invalid base64 PCM: {exc}")
                            continue
                        await _handle_pcm_bytes(pcm_bytes, workspace_hint=msg.get("workspace_path"))

                    elif mtype == "user.interrupt":
                        for ev in tts_cancel_events.values():
                            ev.set()
                        await state.runtime.interrupt_generation(sid, reason="client_interrupt_button")

                    elif mtype == "task.delegate":
                        raw_mode = msg.get("mode", "read_only")
                        try:
                            mode = PermissionMode(raw_mode)
                        except ValueError:
                            await _send_ws_error("task.delegate", f"Invalid permission mode: {raw_mode}")
                            continue
                        try:
                            await state.runtime.delegate_task(
                                session_id=sid,
                                goal=str(msg.get("goal", "Inspect project startup failure")),
                                workspace_path=str(msg.get("workspace_path", cfg.workspace_root)),
                                mode=mode,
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
                            await _send_ws_error(mtype, f"Unknown task: {target_id}")
                            continue
                        if target_task.session_id != sid:
                            state.permissions.audit_event(
                                session_id=sid,
                                task_id=target_id,
                                action="permission.cross_session_denied",
                                allowed=False,
                                reason=f"WebSocket {mtype} denied: task belongs to another session",
                            )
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
                            if raw_rev is not None:
                                try:
                                    exp_rev: int | None = int(raw_rev)
                                except (ValueError, TypeError):
                                    await _send_ws_error("task.approve", "expected_revision must be an integer")
                                    continue
                            else:
                                exp_rev = None
                            try:
                                await state.runtime.approve_task(target_id, expected_revision=exp_rev)
                            except PermissionError:
                                pass

                    elif mtype == "runtime.emergency_stop":
                        for ev in tts_cancel_events.values():
                            ev.set()
                        await state.runtime.emergency_stop(sid)

                    elif mtype == "config.speech":
                        speech_enabled = bool(msg.get("enabled", True))

                    else:
                        await _send_ws_error("ws.unknown_type", f"Unknown message type: {mtype}")

                except WebSocketDisconnect:
                    raise
                except Exception as exc:
                    await _send_ws_error(mtype, f"Message handling error: {exc}")

        except WebSocketDisconnect:
            pass
        finally:
            tts_worker_task.cancel()
            try:
                await tts_worker_task
            except asyncio.CancelledError:
                pass
            state.runtime.unsubscribe(sid, on_runtime_event)
            for ev in tts_cancel_events.values():
                ev.set()
            await state.runtime.close_session(sid, reason="WebSocket disconnected")

    return app


def _list_fixtures(root: Path) -> list[dict[str, str]]:
    if not root.exists() or not root.is_dir():
        return []
    return [
        {"name": p.name, "path": str(p.resolve())}
        for p in sorted(root.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]


def _write_generated_token_file(cfg: SynvelloConfig) -> Path:
    token_file = Path(cfg.db_path).resolve().parent / f".auth_token.{cfg.port}"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(token_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (cfg.auth_token + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    return token_file


def main() -> None:
    cfg = SynvelloConfig()
    print(f"[synvello] Listening on http://{cfg.host}:{cfg.port}/")
    if os.getenv("SYNVELLO_AUTH_TOKEN"):
        print(
            "[synvello] Auth enabled using SYNVELLO_AUTH_TOKEN (pass ?token=<token> on initial browser load; token omitted from logs)."
        )
    else:
        token_file = _write_generated_token_file(cfg)
        print(
            f"[synvello] Auth enabled with generated token saved to {token_file} (0600); "
            f"open http://{cfg.host}:{cfg.port}/?token=$(cat {token_file})"
        )
    uvicorn.run(
        create_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
