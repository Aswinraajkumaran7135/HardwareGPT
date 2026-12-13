# HardwareGPT Architecture (Phases 1–3)

## Layered Trust & Security Boundary

Phase 3 places a deterministic validation and policy boundary in front of all hardware inspection functions so future LLM-generated tool requests are treated strictly as untrusted input:

```text
Untrusted Request / CLI
        │
        ▼
ToolDispatcher (tools/dispatcher.py)
  - Payload byte limit (4096 B) & JSON depth check (<= 4)
  - Immutable TOOL_REGISTRY lookup (tools/registry.py)
  - Strict Pydantic input validation (extra="forbid", strict=True)
  - Policy override rejection & PrivilegePolicy check
  - Immutable static handler dispatch (MappingProxyType)
  - Sanitized SecurityAuditLogger (in-memory ring buffer by default)
        │
        ▼
Inspectors & Single-Pass lshw (inspectors/)
        │
        ├──► CommandRunner (security/command_runner.py)
        │      - shell=False, fixed argv, sanitized LC_ALL=C env
        │      - Streaming stdout/stderr byte cap via Popen + selectors
        │      - start_new_session=True + os.killpg group cleanup (no preexec_fn)
        │      - BoundedSemaphore concurrency cap, zero automatic retries
        │
        └──► ApprovedPathReader (security/path_reader.py)
               - Fixed path_id allow-list (/sys/class/dmi/id/*, /dev/dxg)
               - realpath root containment + O_NOFOLLOW + fstat(S_ISREG)
               - Presence-only stat() on /dev/dxg (never opened)
```

## Least-Privilege Policy & Platform Resource Limits

- **Permission Categories (`security/privilege.py`)**:
  - `unprivileged_read_only`: Allowed for unprivileged Linux utilities and non-identifying sysfs paths.
  - `restricted_privileged`: Permitted only as non-escalating unprivileged reads; tools degrade to `unavailable`/`permission_denied` when `/dev/mem` or restricted DMI nodes are inaccessible.
  - `prohibited`: Always rejected (`sudo`, shells, arbitrary commands, root execution, serials/UUIDs/MACs/credentials/user files).
- **Platform Resource Limit Notes**:
  - Subprocess output and wall-clock timeouts are enforced via `selectors` + `os.killpg` without using `preexec_fn` (which is unsafe in multithreaded Python processes).
  - Linux `RLIMIT_AS` / `RLIMIT_CPU` via `preexec_fn` are intentionally avoided in favor of `start_new_session=True`, streaming byte limits, short timeouts, and `BoundedSemaphore` concurrency capping.

## Future Privileged Helper Architecture (Design Only — Not Implemented in Phase 3)

If future phases require restricted bare-metal hardware telemetry (such as full SMBIOS DIMM tables on native Linux or Windows host-bridge telemetry) without running HardwareGPT as root:
1. **Isolated Helper Boundary:** A separate, unprivileged-facing local daemon/helper (e.g., a root-owned systemd socket service on native Linux or a signed Windows host service for WSL2) exposing **only fixed, read-only RPC operations** (never arbitrary command strings or raw `/dev/mem` dumps).
2. **Authentication & Authorization:** Peer credential verification (`SO_PEERCRED` UID/PID checks over Unix domain sockets or mutual token/ACL checks) combined with explicit per-operation policy consent from the user.
3. **Output Sanitization:** The helper itself must strip serial numbers, UUIDs, asset tags, and MAC addresses before returning typed JSON to the unprivileged HardwareGPT process.
4. **Phase 3 Status:** Documented only — no privileged helper, systemd unit, setuid binary, or sudoers rule is created or activated in Phase 3.
