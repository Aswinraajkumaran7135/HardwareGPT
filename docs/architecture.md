# HardwareGPT Architecture (Phase 1 & Phase 2)

## Design Principles

1. **Zero Arbitrary Command Execution**: External binaries run exclusively through `CommandRunner` using fixed symbolic command IDs, `shell=False`, bounded timeouts, and bounded output sizes.
2. **Narrowly Scoped & Privacy-Preserving Telemetry**: Queries avoid sensitive identifiers wherever possible (`lshw` scoped to `system`, `bus`, `memory`, `display`; `nvidia-smi` queried only for `name,driver_version,memory.total`; `dmidecode` scoped to `bios`, `baseboard`, `memory`). Any sensitive fields returned by tools are kept strictly transient during parsing and never retained in models, CLI, JSON, or error messages.
3. **Single-Pass Shared `lshw` Execution**: `collect_sanitized_lshw()` runs `lshw_json` at most once per full snapshot and shares an immutable, sanitized `SanitizedLshwData` object across `gpu`, `memory_advanced`, `motherboard`, and `bios`.
4. **Honest Availability & Scope Modeling**:
   - Unknown numeric attributes use `None` (`null` in JSON), never `0`.
   - `HardwareScope` distinguishes `wsl_virtual_guest`, `wsl_paravirtualized`, `native_linux_host`, `virtual_machine`, and `unknown` without assuming non-WSL Linux is bare-metal.
   - Missing or permission-restricted hardware metadata degrades cleanly to `status="unavailable"` or `"partial"` with explicit `unavailable_reason` and `sources` provenance.

## Component Overview

```text
CLI (cli.py / __main__.py)
  ├── --section <one>  ──► Selective inspector execution (env + target section)
  └── --section all / --json
        │
        ▼
System Orchestrator (inspectors/system.py)
  ├── inspect_environment()
  ├── inspect_cpu(), inspect_memory(), inspect_storage()
  ├── collect_sanitized_lshw()  ──► single-pass transient sanitization
  └── inspect_gpu(), inspect_advanced_memory(), inspect_motherboard(), inspect_bios()
        │                                    │
        ▼                                    ▼
CommandRunner (security/command_runner.py)   ApprovedPathReader (security/path_reader.py)
  - ALLOWED_COMMANDS + OPTIONAL_COMMANDS      - Fixed path_id allow-list (/sys/class/dmi/id/*)
  - /usr/bin, /bin + explicit dmidecode/smi   - Realpath symlink containment checks
  - shell=False, timeout, max_output_bytes    - Presence-only stat check for /dev/dxg
```

## Security & Privacy Controls

- **Command Allow-Listing**: `/usr/sbin/dmidecode` and `/usr/lib/wsl/lib/nvidia-smi` are individually whitelisted in `EXPLICITLY_APPROVED_EXECUTABLES`; arbitrary `/usr/sbin/` or `/usr/lib/wsl/lib/` binaries are rejected.
- **Symlink-Safe Sysfs Reads**: `ApprovedPathReader` resolves symlinks via `os.path.realpath` and requires the target to remain inside approved sysfs roots with an unchanged attribute filename, blocking symlink escapes and any path containing `serial`, `uuid`, `asset`, or `mac`.
- **Bounded Reads & Outputs**: Sysfs text reads are capped at `4096` bytes; subprocess stdout/stderr sizes are capped (`1 MiB` default) to prevent unbounded memory consumption.
- **No Privilege Escalation**: No `sudo`, no setuid helpers, and no system modifications.

## Scope Boundary (Phase 2)

Phase 2 covers deterministic, read-only local hardware inspection only. Ollama, LLM integration, RAG, conversation memory, UI, and host-side Windows bridge services are intentionally out of scope for Phase 2.
