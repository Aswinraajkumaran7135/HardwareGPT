# HardwareGPT — AI-Powered Linux Hardware Assistant

HardwareGPT is a modular Python assistant for inspecting Linux system hardware safely and transparently.

- **Phase 1** established the read-only telemetry foundation, strict allow-listed command execution engine, Pydantic v2 data models, and explicit WSL2 vs physical hardware scope modeling.
- **Phase 2** added editable installation, an approved sysfs/device path reader, GPU detection (with WSL2 paravirtualization handling), advanced physical RAM slot/DIMM inspection, motherboard manufacturer/model detection, BIOS firmware detection, and strict privacy filtering.
- **Phase 3** adds an untrusted-input security boundary for future AI tool calling: an immutable tool registry, a deterministic policy-enforcing tool dispatcher, streaming subprocess output bounds with process-group cleanup, TOCTOU-hardened sysfs reads, a least-privilege policy, and ephemeral sanitized security audit logging.

## Security & Inspection Architecture (Phases 1–3)

- **Strict Tool Registry & Deterministic Dispatcher** (`src/hardwaregpt/tools/`)
  - Immutable `MappingProxyType` registry of 9 approved read-only tools (`get_environment_info`, `get_cpu_info`, `get_memory_info`, `get_memory_hardware_info`, `get_storage_info`, `get_gpu_info`, `get_motherboard_info`, `get_bios_info`, `get_hardware_snapshot`).
  - Strict Pydantic v2 input schemas (`extra="forbid"`, `strict=True`), request size/depth bounds (`4096` bytes / depth `4`), rejection of policy-override keys, and static handler mapping (no `eval`, `exec`, `importlib`, or `shell=True`).
- **Hardened Command Runner** (`src/hardwaregpt/security/command_runner.py`)
  - Strictly allow-listed command IDs with fixed arguments and normalized trusted paths (`/usr/bin/`, `/bin/`, and explicitly approved `/usr/sbin/dmidecode` and `/usr/lib/wsl/lib/nvidia-smi`).
  - Non-blocking chunked `Popen` streaming reads via `selectors` enforce `max_output_bytes` *during execution* (not post-buffering).
  - Isolated process sessions (`start_new_session=True`, zero `preexec_fn`) ensure timed-out or over-limit process groups are terminated cleanly, with bounded concurrency (`BoundedSemaphore`) and zero automatic retries.
- **TOCTOU-Hardened Path Reader** (`src/hardwaregpt/security/path_reader.py`)
  - Fixed symbolic `path_id` allow-list for non-identifying `/sys/class/dmi/id/*` attributes and `/dev/dxg` presence-only checks.
  - Uses `O_NOFOLLOW | O_CLOEXEC` + `os.fstat(fd)` regular-file verification and bounded reads (`4096` bytes), blocking symlink escapes and `serial`/`uuid`/`asset`/`mac` paths.
- **Least-Privilege Policy & Audit Logging** (`src/hardwaregpt/security/privilege.py`, `audit_log.py`)
  - Explicit permission categories (`unprivileged_read_only`, `restricted_privileged`, `prohibited`); refuses root execution and `sudo`/elevation.
  - Ephemeral in-memory structured audit log (`SecurityAuditLogger`) that scrubs UUIDs, MACs, serials, and secrets; persistent logging is off by default.

## Quick Start (WSL2 Ubuntu)

```bash
# Run full human-readable inspection
.venv/bin/hardwaregpt

# Run via Python module entrypoint
.venv/bin/python -m hardwaregpt

# Run structured JSON output
.venv/bin/hardwaregpt --json

# List Phase 3 registered tools, permissions, timeouts, and availability
.venv/bin/hardwaregpt --list-tools
.venv/bin/hardwaregpt --list-tools --json

# Inspect a specific section
.venv/bin/hardwaregpt --section gpu

# Run full test suite
.venv/bin/pytest
```
