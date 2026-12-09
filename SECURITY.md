# Security Policy

## Scope & Threat Model

Synvello runs locally against a developer-configured workspace root (`SYNVELLO_WORKSPACE_ROOT`).
Its security boundaries are enforced in Python outside the LLM:

- **Authentication & Origin/Host Validation**: HTTP `/api/*` and WebSocket `/ws` require a per-launch or configured bearer/cookie token (`SYNVELLO_AUTH_TOKEN`), strict `Origin` allowlist matching, and `Host` validation. The development server binds to `127.0.0.1` by default and must not be exposed publicly without TLS and reverse-proxy auth.
- **Session Isolation**: Tasks, control actions (`task.approve`, `task.steer`, `task.cancel`), and `/api/tasks` / `/api/audit` queries are strictly session-scoped.
- **Workspace Containment**: All file operations reject path traversal, symlinks escaping the workspace, non-regular files (FIFOs/devices/sockets), and global-root delegation. File reads are bounded (`256 KiB` cap).
- **Command Execution Disabled by Default**: `run_command` is disabled by default (`SYNVELLO_ALLOW_COMMAND_EXECUTION=0`) and must remain disabled unless an OS-level sandbox (e.g. bubblewrap/seccomp/container) is explicitly configured and verified.
- **Untrusted Data Fencing & Secret Redaction**: Tool outputs are scrubbed for common credential formats and wrapped in untrusted-data fences with neutralized delimiters before entering LLM context.
- **Audit Integrity**: Permission decisions and denials are hash-chained (`prev_hash` / `entry_hash`) in memory and SQLite.

## Reporting a Vulnerability

Please report security issues privately to the repository maintainers via GitHub Security Advisories rather than opening a public issue. Include reproduction steps, affected commit SHA, and impact.
