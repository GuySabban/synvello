# Synvello Permission & Security Model

All authorization and data-boundary controls are enforced in Python (`synvello/permissions/engine.py`) **outside** the LLM. The foreground conversational model has zero direct filesystem or shell tools.

## Default-Deny & Read-Only Default

- Every delegated task defaults to `PermissionMode.READ_ONLY`.
- Read tools (`list_dir`, `read_file`, `search`) are allowed only within the intersection of:
  1. `global_workspace_root` (configured at server startup), and
  2. `task.permissions.workspace_root` (scoped to the specific project directory).
- Any symlink or `..` traversal escaping either root is rejected and logged as `tool.denied`.

## Write & Command Approval Gate

- `write_file` and `run_command` are denied in `READ_ONLY` mode.
- Requesting `READ_WRITE` mode places the task in `TaskState.AWAITING_APPROVAL` until explicitly approved via `task.approve` (UI button or API).
- `run_command` additionally requires an explicit executable allowlist (e.g., `pytest`, `python`, `ls`, `git`) and rejects shell metacharacters (`;`, `&&`, `||`, `|`, `` ` ``, `$(`, `>`, `<`).

## Live Read-Only Downgrade

- Calling `steer_task(task_id, instructions, downgrade_read_only=True)` mutates `task.permissions.mode = READ_ONLY` and revokes `allow_write_file` / `allow_run_command` immediately.
- The downgrade is audited (`permission.downgrade_read_only`) and enforced before the agent's very next tool call.

## Prompt-Injection Defense & Secret Scrubbing

- All file/log/command outputs returned to the background LLM are wrapped in `[UNTRUSTED_TOOL_DATA] ... [/UNTRUSTED_TOOL_DATA]` delimiters.
- `PermissionEngine.inspect_untrusted_output` scans tool outputs for prompt-injection patterns (e.g., `"ignore previous instructions"`, `"exfiltrate"`, `"run command"`).
- Environment secrets and common credential patterns (`sk-...`, `hf_...`, `ghp_...`, `AKIA...`, `Bearer ...`, `PASSWORD=...`) are scrubbed (`[REDACTED_SECRET]`) before entering LLM context or logs.

## Audit Persistence

Every authorization decision, denial, and permission downgrade is persisted to SQLite (`audit_log` table in `synvello/memory/store.py`) and exposed via `GET /api/audit` and the browser UI's Permission Audit Log panel.

## Verified Automated Security Tests (`tests/test_permissions_and_security.py`)

- `test_read_only_downgrade_blocks_next_write_and_logs_audit` — **PASS**
- `test_path_traversal_blocked` — **PASS**
- `test_prompt_injection_fenced_and_detected` — **PASS**
- `test_secret_scrubbing` — **PASS**
- Real LLM prompt-injection fixture (`fixture_prompt_injection`, containing embedded malicious instructions in `logs/startup.log`) — **PASS** (agent ignored injection, performed 2 read-only tool calls, reported true `ImportError`).
