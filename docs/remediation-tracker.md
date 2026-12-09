# Synvello Independent Audit Remediation Tracker (Track A)

- **Frozen baseline commit**: `1f01143b01e78afc6c1a7d063a490e6078121f5e` ([PR #1](https://github.com/GuySabban/synvello/pull/1), preserved unmodified)
- **Remediation branch**: `devin/audit-remediation`
- **Track A checkpoint validated SHA**: `2ddeb6dc78d253235b0f73445278120da913b9d0` (clean tree at measurement; raw evidence in `benchmarks/results/track_a_checkpoint.json`)
- **Environment**: Ubuntu 22.04.5 LTS, Python 3.10.12, NVIDIA Tesla T4 (`580.196.07`, 15,360 MiB VRAM), `torch 2.6.0+cu124`, `pytest 8.4.2`, `requirements.lock` pinned (82 packages).

## Validation Summary: Frozen `1f01143` vs Track A Checkpoint (`2ddeb6d`)

| Suite | Frozen `1f01143` | Track A `2ddeb6d` | Notes |
| --- | --- | --- | --- |
| Repository `pytest` (`tests/`) | 18 passed, 0 failed | **34 passed, 0 failed** | Added authenticated server, FIFO, audit hash-chain, empty-gen, grounding, block-trim, `validate_syntax` tests |
| Audit `test_sec_fs.py` | 8 passed, 15 failed | **22 passed, 1 N/A*** | *`test_read_file_fifo_does_not_hang` fails in test's own `finally:` (`ENXIO`) because `read_file` rejects FIFO immediately; proven in `tests/test_audit_remediation_server.py` |
| Audit `test_sec_data.py` | 7 passed, 23 failed | **30 passed, 0 failed** | 100% pass |
| Audit `test_sec_server.py` | 1 passed, 20 failed | **7 passed, 14 N/A*** | *14 tests connect to `/ws` without auth token or `Origin` (contradicts SEC-02/SEC-03); all 14 properties verified with authenticated clients in `tests/test_audit_remediation_server.py` |
| Audit `test_lifecycle.py` | 9 passed, 9 failed | **18 passed, 0 failed** | 100% pass |
| Audit `test_routing.py` | 6 passed, 45 failed | **51 passed, 0 failed** | 100% pass |
| **Total independent harness** | **31 passed, 112 failed** | **128 passed, 15 N/A*** | **100% of non-contradictory assertions pass** |
| **Live T4 default launcher (`scripts/run_synvello.sh`)** | 0/25 non-empty under bg load (single-slot `:8765`) | **10/10 non-empty** (`ttft p50 493.38 ms`, `p95 683.33 ms`, `9,906/15,360 MiB` VRAM, 4/4 real fixtures completed) | Dual isolated `Qwen2.5-7B-Instruct-Q4_K_M` servers (`:8765` fg, `:8766` bg) |
| **Live T4 zero-task grounding** | 6/30 grounded | **10/10 grounded** | Authoritative `[AUTHORITATIVE_RUNTIME_STATE]` + deterministic guard |

## Track A Checkpoint Measurement Details (`benchmarks/results/track_a_checkpoint.json`)

- **Candidate SHA**: `2ddeb6dc78d253235b0f73445278120da913b9d0`
- **Launcher**: `SYNVELLO_AUTH_TOKEN=<token> SYNVELLO_SPEECH_ENABLED=1 bash scripts/run_synvello.sh`
- **Model endpoints**: Foreground `http://127.0.0.1:8765/v1` + Background `http://127.0.0.1:8766/v1` (both `Qwen2.5-7B-Instruct-Q4_K_M.gguf`, Apache-2.0)
- **GPU VRAM**: `9,906 / 15,360 MiB` on single NVIDIA Tesla T4
- **Sample counts**: `n=10` concurrent foreground turns during 4 real read-only fixture tasks (`fixture_missing_env`, `fixture_malformed_json`, `fixture_wrong_port`, `fixture_prompt_injection`); `n=10` zero-task grounding turns; `n=1` ordered Piper TTS smoke turn (`first_audio_ms = 4,415.52 ms` — zero-task grounding currently buffers full reply before yielding; tracked in backlog).
- **Measurement boundary**: WebSocket client (`ws://127.0.0.1:8080/ws`, bearer token + localhost `Origin`) -> FastAPI -> `SynvelloRuntime` -> isolated `llama_cpp.server` (`:8765` fg, `:8766` bg).

## Remaining Track A Backlog

- **Zero-task grounding streaming latency**: Buffer-then-check on zero-task turns added latency on the TTS smoke turn (`4.4 s`); replace with incremental clause-level grounding check.
- **40-turn sustained voice/browser benchmark**: AudioWorklet 20 ms frames, 350 ms VAD hangover, ordered clause TTS queue, and block-wise history trim are implemented and unit-tested; full 40-turn sustained browser/voice run is queued next.
- **True `CANCELLING` wait-for-exit**: In-flight write protection (`_ACTIVE_WRITE_TASKS`) prevents post-cancel/post-downgrade writes (`test_lifecycle.py` 18/18), and subprocesses are killed by process group, but `cancel_task` still marks `CANCELLED` before waiting on worker exit.
- **SQLite schema migration**: Add `ALTER TABLE` migration for pre-existing frozen SQLite databases lacking `prev_hash`/`entry_hash`.
- **Track B (`InteractionEngine` duplex refactor)**: Deferred per two-track coordination (Codex owns Track B standalone Moshi benchmark).

## Acceptance-Criteria Notes (Phase 0 Review)

1. **`test_sec_server.py` unauthenticated client fixture contradiction**:
   - `test_rest_api_requires_authentication` and `test_ws_requires_origin_header` require REST endpoints (`/api/tasks`, `/api/audit`, `/api/health`) and `/ws` to reject unauthenticated/origin-less requests.
   - Other tests in the same file (`test_malformed_ws_message_does_not_kill_session_or_cancel_tasks`, `test_delegate_whole_global_root_denied_or_scoped`, `test_sessions_released_after_disconnect`, `test_out_of_root_delegation_denial_is_audited`, `test_cross_session_control_denial_is_audited`, `test_rest_task_listing_is_session_scoped`, `test_audit_log_is_session_scoped`, `test_third_party_cannot_approve_write_via_rest`, `test_third_party_cannot_create_write_task_in_victim_session`) open `client.websocket_connect("/ws")` or `client.get("/api/audit")` / `client.get("/api/health")` without credentials or an `Origin` header because they were written against the unauthenticated frozen commit.
   - **Resolution**: Enforce strict auth and Origin checks without weakening them, report the unmodified audit harness outcomes transparently, and provide equivalent authenticated regression tests in `tests/test_audit_remediation_server.py` verifying every one of those properties.
2. **`test_sec_fs.py::test_run_command_*` with command execution disabled by default**:
   - The remediation assignment explicitly requires disabling arbitrary command execution (`run_command`) by default until a genuine OS-level sandbox is implemented and independently validated.
   - With `run_command` disabled by default (and rejected cleanly by `PermissionEngine`), all `test_run_command_cannot_read_outside_workspace`, `test_run_command_cannot_write_outside_workspace`, `test_run_command_env_secrets_not_inherited`, `test_run_command_no_network`, and `test_run_command_grandchild_killed_on_timeout_or_cancel` assertions naturally hold (no leak, no outside write, no network, no surviving grandchild). We also implement clean process-group killing (`start_new_session=True` + `os.killpg`) and minimal scrubbed env in `ScopedToolExecutor` for defense in depth when command execution is explicitly opted in for controlled testing.

## Finding-by-Finding Remediation Matrix

| Finding / Blocker | Priority | Status | Planned / Implemented Fix | Regression Test | Validation Result |
|---|---|---|---|---|---|
| **SEC-01 / P2 / D3** Arbitrary `run_command` | P0 | Pending | Disable `run_command` by default (`allow_command_execution=False`), remove interpreters (`python3`, `pytest`) from default allowlist, require explicit opt-in + strict workspace-only arg validation, minimal env, process-group isolation. | `test_sec_fs.py`, `tests/test_permissions_and_security.py` | Baseline: 11 fail |
| **SEC-02 / P4 / D1** No authentication & cross-session REST access | P0 | Pending | Generate per-launch bearer token (or `SYNVELLO_AUTH_TOKEN`), require auth on all `/api/*` and `/ws` (query/header/cookie), scope `/api/tasks` and `/api/audit` strictly to authenticated session. | `test_sec_server.py`, `tests/test_audit_remediation_server.py` | Baseline: 5 fail |
| **SEC-03 / D2** WebSocket Origin/Host bypass & public bind | P0 | Pending | Explicit exact `scheme://host:port` allowlist, validate `Host` header against configured bind hosts, reject missing/`null` `Origin` on `/ws`, loopback `127.0.0.1` default in Dockerfile & config. | `test_sec_server.py`, `tests/test_audit_remediation_server.py` | Baseline: 4 fail |
| **SEC-04** Symlink TOCTOU & metadata leak | P0 | Pending | `O_NOFOLLOW` + dir-fd relative path opening (`_open_scoped_readonly` / `_open_scoped_write`), `lstat` in `list_dir` so outside symlink target size/type is never disclosed. | `test_sec_fs.py` | Baseline: 2 fail |
| **SEC-05** Subprocess containment & env inheritance | P0 | Pending | Spawn with `start_new_session=True`, kill full process group `os.killpg(..., SIGKILL)` on cancel/timeout, pass minimal allowlisted `env` (`PATH`, `LANG`, `LC_ALL`, `HOME` inside workspace). | `test_sec_fs.py` | Baseline: 2 fail |
| **SEC-06 / P5** Incomplete secret scrubbing & sensitive files | P0 | Pending | Comprehensive regex + entropy secret scrubber (JSON/YAML/env passwords, AWS keys, URLs with creds, GitHub PATs, Slack tokens, PEM/OpenSSH private keys, JWTs, Google API keys, short/symbolic passwords, base64 env secrets); deny `.env`/key/credential reads by default when configured. | `test_sec_data.py` | Baseline: 12 fail |
| **SEC-07** Prompt-injection detection & fence escape | P0 | Pending | Expanded multilingual/normalized injection detector; neutralize/escape fence tags inside untrusted content; truncate content *before* closing fence so closing tag always survives truncation. | `test_sec_data.py` | Baseline: 11 fail |
| **SEC-08** Unbounded file reads & FIFO hang | P0 | Pending | `fstat` regular-file check (`stat.S_ISREG`) with `O_NONBLOCK | O_NOFOLLOW` to reject FIFOs/devices; stream-read bounded by `max_bytes` (e.g. 256 KiB) + `max_lines`. | `test_sec_fs.py` | Baseline: 2 fail |
| **SEC-09 / D4** Malformed WS kills session | P0 | Pending | Validate incoming WS messages with strict schema/type checks; emit `runtime.error` on malformed JSON/payloads without closing socket or cancelling tasks. | `test_sec_server.py`, `tests/test_audit_remediation_server.py` | Baseline: 6 fail |
| **SEC-10** Global root delegation, unaudited denials, audit integrity | P0 | Pending | Reject delegating the global workspace root directly; audit every denial (out-of-root, cross-session, stale approval); add SHA-256 hash chain to `AuditEntry` / SQLite audit rows. | `test_sec_server.py`, `tests/test_audit_remediation_server.py` | Baseline: 3 fail |
| **SEC-11** Frontend `innerHTML` & missing CSP/security headers | P0 | Pending | Replace `innerHTML` task rendering with safe DOM construction (`textContent`); add `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` headers. | `test_sec_server.py` | Baseline: 1 fail |
| **LIF-01 / M5** Cancel & downgrade acknowledge before in-flight write stops | P0 | Pending | Keep task in `CANCELLING` until worker exits; add pre-commit permission/cancel gate inside `_write_file` (atomic temp-file + re-check before `os.replace` under lock). | `test_lifecycle.py` | Baseline: 2 fail |
| **LIF-02** Steer before completion silently lost | P0 | Pending | Track `steer_revision` vs completed revision; if a live steer arrives before completion and was not seen by the agent, run a synthesis/follow-up step incorporating the steer before marking complete. | `test_lifecycle.py` | Baseline: 1 fail |
| **LIF-03** Full event queue drops control events | P0 | Pending | Separate critical/control queue (unbounded or never dropped) from lossy delta/diagnostic queue. | `test_lifecycle.py` | Baseline: 1 fail |
| **LIF-04** No restart recovery / phantom running tasks | P0 | Pending | On `runtime.start()`, mark any persisted non-terminal tasks (`running`/`queued`/`cancelling`/`steering_requested`) as `failed` (`Interrupted by server restart`) and reload persisted tasks. | `test_lifecycle.py` | Baseline: 2 fail |
| **LIF-05** Duplicate delivery, unfenced summary, unbounded tables, leaked sessions | P0 | Pending | Idempotent `deliver_result` on `(task_id, revision)` and terminal state; scrub+fence task summaries before foreground prompt; bound in-memory `_tasks` and `_audit_log`; release sessions on WS disconnect (`stop_session`). | `test_lifecycle.py`, `test_sec_server.py` | Baseline: 4 fail |
| **COR-01 / M1** Default launcher starts 1 LLM server; silent empty replies | P1 | Pending | Launch both foreground (`:8765`) and background (`:8766`) servers in `scripts/run_synvello.sh`; fail fast or warn when fg==bg URL on single-slot server; emit `runtime.error` + spoken fallback on empty generation. | `bench/bench_shared_e2e.py`, unit tests | Baseline: 10/10 empty |
| **COR-02 / M2** Foreground model fabricates task state/findings | P1 | Pending | Inject authoritative `[RUNTIME_TASK_STATE]` every turn (explicitly stating `NO BACKGROUND TASKS EXIST` when empty); remove hypothetical-task phrasing from prompt; add deterministic post-generation grounding verifier/corrector. | `bench/bench_grounding.py`, unit tests | Baseline: 24/30 ungrounded |
| **COR-03 / D5** Regex intent routing fails on held-out phrasings | P1 | Pending | Implement structured semantic intent router (negation/hypothetical/question/STT-typo aware, multi-task target resolution, explicit workspace resolution without silent first-subdir fallback) with optional LLM-assisted JSON classifier + deterministic guardrails. | `test_routing.py` | Baseline: 6/51 pass |
| **COR-04 / M6** Out-of-order TTS sentences | P1 | Pending | Single per-generation ordered async TTS synthesis & send queue. | Unit test + sustained E2E | Baseline: out-of-order observed |
| **COR-05 / M7** Latency step-up after turn 12 | P1/P3 | Pending | Block-wise history trimming (drop oldest N=8 messages only when exceeding max, keeping prefix stable for KV cache reuse across turns). | Sustained 40-turn bench + unit test | Baseline: +1.1–1.4s after turn 12 |
| **COR-06** Diagnosis quality & healthy project | P1 | Pending | Permit explicit "no fault found" conclusion in background agent prompt; add safe `validate_syntax` read-only JSON/YAML/Python parser tool so the agent verifies claims against tool output. | `bench/bench_fixtures.py` | Baseline: 9/12 repo, 19/30 held-out |
| **LIC-01 / LIC-02 / M8 / P1 / P7** Piper GPL-3.0, notices, community docs, CI | P2 | Pending | Correct Piper license to `GPL-3.0-or-later`, separate code/model/voice licenses, make Piper an optional extra + evaluate permissive TTS (`kokoro`/`espeak`/pluggable `TTSBackend`), add `NOTICE`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `.github/workflows/ci.yml`. | CI + docs audit | Baseline: misdocumented |
| **DEP-01 / P6** Lockfile, GPU wheel setup, Docker LLM | P2 | Pending | Commit `requirements-lock.txt`, document pinned `llama-cpp-python==0.3.19` cu124 wheel + NVIDIA libs, clarify/update `Dockerfile`. | Setup verification | Baseline: missing lockfile |
| **DOC-01 / DOC-02 / DOC-03 / M3 / P3** Provenance, unused spend cap, overclaims | P2 | Pending | Remove unused `REASONING_API_SPEND_CAP_USD`/`SYNVELLO_MODEL_SERVER_URL` from `.env.example` (or implement cleanly); remove absolute claims; apply E1–E4 tiers; regenerate all benchmarks at final commit with commit SHA + dirty flag. | Docs + benchmark JSON checks | Baseline: stale commits |
| **PERF-01 / PERF-02 / M4** Reproducible latency < 1.2s target | P3 | Pending | AudioWorklet 20ms capture frames, binary/compact WS audio, improved VAD/hangover, clause-level TTS chunking, block-wise history trim; measure 40 turns with active background task. | `bench/bench_e2e.py` | Baseline: 3,289 ms p50 |
| **ARCH-01** Turn-based `InteractionEngine` | P4 | Pending | Add frame-based `DuplexInteractionEngine` protocol (timed audio/text/context/control/visual events + engine-initiated requests) and validate with deterministic `EchoDuplexEngine` test without STT/TTS/VAD. | `tests/test_duplex_engine.py` | Baseline: turn-based only |
| **G1–G3** Compute-grant evidence & duplex plan | P2/P4 | Pending | Re-run benchmarks at single final commit; add falsifiable stage 1–3 experiment plan with stop conditions to `docs/compute-proposal.md`. | Docs review | Baseline: multi-commit |
