# HardwareGPT Architecture (Phase 1)

## Design Goals

1. **Zero Arbitrary Command Execution**: Every external Linux binary call goes through a single audited gate (`CommandRunner`) with fixed command IDs and no user-supplied arguments.
2. **Typed, Explicit Telemetry**: All outputs are normalized into immutable Pydantic v2 models (`HardwareSnapshot`) suitable for both terminal display and downstream LLM/tool consumption in later phases.
3. **Honest Virtualization Boundary**: Hardware metrics are explicitly tagged with a `HardwareScope` (`wsl_virtual_guest`, `native_linux_host`, or `unknown`) and descriptive notes so virtualized WSL2 resources are never misrepresented as direct bare-metal laptop measurements.
4. **No Privilege Escalation**: All Phase 1 checks run as an unprivileged user without `sudo` or system configuration changes.

## Component Overview

```text
CLI (cli.py / __main__.py)
  │
  ▼
System Orchestrator (inspectors/system.py)
  ├──► inspect_environment() ──┐
  ├──► inspect_cpu()         ──┼──► CommandRunner (security/command_runner.py)
  ├──► inspect_memory()      ──┤       │
  └──► inspect_storage()     ──┘       ▼
                                subprocess.run(argv, shell=False, timeout=..., env=sanitized)
```

### 1. Security Layer (`src/hardwaregpt/security/command_runner.py`)

`CommandRunner` enforces the following invariants before and during every invocation:
- **Static Allow-List (`ALLOWED_COMMANDS`)**: Maps symbolic IDs (`uname_all`, `proc_version`, `lscpu_json`, `free_bytes`, `lsblk_json`, `df_bytes`) to immutable `CommandSpec` definitions.
- **Absolute Trusted Paths**: Executables must be absolute paths under `/usr/bin/` or `/bin/`, free of `..` traversal segments and control characters, and verified to exist as executable files.
- **Fixed Arguments Only**: `CommandRunner.run(command_id, timeout_seconds=...)` accepts no extra CLI flags or raw command strings.
- **No Shell**: `subprocess.run(..., shell=False)` prevents shell expansion, chaining, piping, or redirection.
- **Sanitized Environment & Timeouts**: Forces `LC_ALL=C` and `LANG=C` for deterministic parsing, restricts `PATH` to `/usr/bin:/bin`, and enforces bounded timeouts (`0 < timeout <= 30.0s`).

### 2. Inspection Layer (`src/hardwaregpt/inspectors/`)

- **`environment.py`**: Parses `uname -a`, `/proc/version`, and `lscpu -J` hypervisor fields to detect WSL2 (`wsl_virtual_guest`) vs native Linux.
- **`cpu.py`**: Parses `lscpu -J` JSON entries into `CpuInfo`, preserving cache topology and hypervisor context.
- **`memory.py`**: Parses `free -b` byte counters into `MemoryInfo` (`Mem:` and `Swap:`).
- **`storage.py`**: Parses `lsblk -J -b` block devices and `df -B1 -P` mountpoints into `StorageInfo`, distinguishing `wsl_virtual_root`, `windows_host_drive` (`/mnt/c`, etc.), and `virtual_or_wsl_runtime` mounts.
- **`system.py`**: Coordinates the inspectors into a timestamped `HardwareSnapshot` along with explicit Phase 1 limitation disclosures.

### 3. Data Models (`src/hardwaregpt/models.py`)

All models are frozen Pydantic v2 `BaseModel` classes (`ConfigDict(frozen=True)`) with integer byte bounds (`ge=0`) and literal enums for `HardwareScope` and `FilesystemClassification`.

## Phase 1 Limitations & Future Phases

- **WSL2 Telemetry Boundary**: Cannot directly query physical laptop GPU PCIe devices, battery status, thermal sensors, fan speeds, or NVMe SMART attributes from inside WSL2 without future opt-in Windows host bridge integration.
- **Read-Only Scope**: Phase 1 includes no diagnostic benchmarks, stress tests, configuration writers, or LLM/AI reasoning layer yet.
