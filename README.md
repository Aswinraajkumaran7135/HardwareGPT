# HardwareGPT — AI-Powered Linux Hardware Assistant

HardwareGPT is a modular Python assistant for inspecting Linux system hardware safely and transparently.

- **Phase 1** established the read-only telemetry foundation, strict allow-listed command execution engine, Pydantic v2 data models, and explicit WSL2 vs physical hardware scope modeling.
- **Phase 2** adds editable installation, an approved sysfs/device path reader, GPU detection (with WSL2 paravirtualization handling), advanced physical RAM slot/DIMM inspection, motherboard manufacturer/model detection, BIOS firmware detection, and strict privacy filtering against sensitive hardware identifiers.

## Capabilities (Phase 1 & Phase 2)

- **Secure Command Runner** (`src/hardwaregpt/security/command_runner.py`)
  - Strictly allow-listed symbolic command IDs (`ALLOWED_COMMANDS` and `OPTIONAL_COMMANDS`).
  - Executables restricted to `/usr/bin/`, `/bin/`, and explicitly approved individual paths (`/usr/sbin/dmidecode`, `/usr/lib/wsl/lib/nvidia-smi`).
  - Always executes with `shell=False`, sanitized environment variables (`LC_ALL=C`, minimal `PATH`), bounded timeouts, and bounded output sizes (`max_output_bytes`).
- **Approved Hardware Path Reader** (`src/hardwaregpt/security/path_reader.py`)
  - Fixed symbolic `path_id` access for non-identifying `/sys/class/dmi/id/*` attributes and `/dev/dxg` device-presence checks (never reads `/dev/dxg` contents).
  - Safely validates legitimate sysfs symlinks while blocking symlink escapes and forbidden identifier paths (`serial`, `uuid`, `asset`, `mac`).
- **Hardware Inspectors** (`src/hardwaregpt/inspectors/`)
  - **Environment (`environment.py`)**: Distinguishes `wsl_virtual_guest`, `virtual_machine`, `native_linux_host` (without assuming bare-metal), and `unknown`.
  - **CPU (`cpu.py`)**: Collects CPU model, architecture, caches, and VM-visible vCPU topology (`lscpu -J`).
  - **Memory (`memory.py`, `memory_advanced.py`)**: Collects VM/OS byte counters (`free -b`) and, where accessible, physical DIMM slots, memory type, speed, and maximum capacity (`dmidecode -t memory` / `lshw` banks).
  - **Storage (`storage.py`)**: Collects block devices (`lsblk -J -b`) and filesystems (`df -B1 -P`), separating WSL virtual disks from Windows host 9P/drvfs mounts.
  - **GPU (`gpu.py`)**: Combines `lspci -vmm -nn`, single-pass sanitized `lshw`, `/dev/dxg` presence, and optional `nvidia-smi` (`/usr/bin/nvidia-smi` or `/usr/lib/wsl/lib/nvidia-smi`) without misidentifying Microsoft Basic Render Driver as a physical GPU.
  - **Motherboard & BIOS (`motherboard.py`, `bios.py`)**: Inspects approved `/sys/class/dmi/id/*` attributes, shared sanitized `lshw`, and optional `dmidecode`, reporting `unavailable` when inaccessible rather than guessing.
- **Privacy Guarantee**: Serial numbers, hardware UUIDs, MAC addresses, and asset tags are never collected or exposed in models, CLI text, JSON output, errors, or logs.

## Quick Start (WSL2 Ubuntu)

HardwareGPT is installed in editable mode inside `.venv` (Python 3.14.4), so no `PYTHONPATH` is required:

```bash
# Run full human-readable inspection
.venv/bin/hardwaregpt

# Run via Python module entrypoint
.venv/bin/python -m hardwaregpt

# Run structured JSON output
.venv/bin/hardwaregpt --json

# Inspect a specific section (runs only required inspectors)
.venv/bin/hardwaregpt --section gpu
.venv/bin/hardwaregpt --section memory
.venv/bin/hardwaregpt --section motherboard
.venv/bin/hardwaregpt --section bios

# Run full test suite
.venv/bin/pytest
```

## WSL2 vs Physical Hardware Notice

Inside WSL2 Ubuntu:
- **GPU**: `Microsoft Corporation Basic Render Driver` (`dxgkrnl`) and `/dev/dxg` indicate a **WSL2 paravirtualized display interface**, not a specific physical GPU or VRAM size. Physical GPU details are only reported if an active GPU bridge such as `nvidia-smi` is present.
- **RAM Slots, Motherboard & BIOS**: WSL2 does not expose `/sys/class/dmi/id/` and unprivileged `dmidecode` cannot read `/dev/mem`, so physical DIMM slots, RAM type/speed/max capacity, motherboard, and BIOS fields are accurately reported as `unavailable` with `null` numeric fields rather than guessed or defaulted to `0`.
