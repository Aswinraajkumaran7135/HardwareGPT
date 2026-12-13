# HardwareGPT — AI-Powered Linux Hardware Assistant

HardwareGPT is a modular Python assistant for inspecting Linux system hardware safely and transparently. **Phase 1** establishes the core read-only telemetry foundation, strict command execution security, Pydantic data models, and explicit distinction between **WSL2 virtualized guest resources** and **physical laptop hardware**.

## Phase 1 Capabilities

- **Secure Command Runner** (`src/hardwaregpt/security/command_runner.py`)
  - Strictly allow-listed symbolic command IDs (`ALLOWED_COMMANDS`).
  - Absolute executable paths restricted to `/usr/bin/` and `/bin/`.
  - Always executes with `shell=False`, sanitized environment variables (`LC_ALL=C`, minimal `PATH`), and bounded timeouts.
  - Rejects runtime arguments, shell strings, path traversal, and unregistered commands.
- **Read-Only Hardware Inspectors** (`src/hardwaregpt/inspectors/`)
  - **Environment & Boundary (`environment.py`)**: Detects WSL2 vs native Linux (`uname -a`, `/proc/version`, `lscpu -J`) and flags `wsl_virtual_guest` scope.
  - **CPU (`cpu.py`)**: Collects CPU model, architecture, cache sizes, hypervisor details, and VM-visible vCPU topology (`lscpu -J`).
  - **Memory (`memory.py`)**: Collects VM-allocated RAM and swap counters in bytes (`free -b`).
  - **Storage (`storage.py`)**: Collects virtual block devices (`lsblk -J -b`) and mounted filesystems (`df -B1 -P`), classifying WSL virtual root disks, Windows host 9P/drvfs mounts (`/mnt/c`, etc.), and runtime mounts.
- **Typed Schemas & CLI** (`src/hardwaregpt/models.py`, `src/hardwaregpt/cli.py`)
  - Validated Pydantic v2 models (`HardwareSnapshot`) supporting both human-readable reports and structured `--json` output.

## Project Structure

```text
/home/dell/HardwareGPT/
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── README.md
├── docs/
│   ├── architecture.md
│   └── progress.md
├── src/hardwaregpt/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── models.py
│   ├── security/
│   │   ├── __init__.py
│   │   └── command_runner.py
│   └── inspectors/
│       ├── __init__.py
│       ├── cpu.py
│       ├── environment.py
│       ├── memory.py
│       ├── storage.py
│       └── system.py
└── tests/
    ├── __init__.py
    ├── test_cli_smoke.py
    ├── test_command_runner_security.py
    └── test_inspectors.py
```

## Quick Start (WSL2 Ubuntu)

From `/home/dell/HardwareGPT` using the pre-configured `.venv` (Python 3.14.4):

```bash
# Run human-readable hardware inspection
PYTHONPATH=src .venv/bin/python -m hardwaregpt

# Run structured JSON output
PYTHONPATH=src .venv/bin/python -m hardwaregpt --json

# Inspect a single section (env, cpu, memory, storage, all)
PYTHONPATH=src .venv/bin/python -m hardwaregpt --section cpu

# Run automated smoke and security tests
.venv/bin/pytest
```

## WSL2 vs Physical Laptop Hardware Notice

When running inside WSL2 Ubuntu, HardwareGPT observes the **WSL2 Linux utility VM** managed by Microsoft Hyper-V:
- **CPU**: Model name and instruction flags pass through from the physical host CPU, while core/CPU counts reflect vCPUs exposed to the WSL2 VM. Bare-metal sensors (CPU/GPU temperatures, fan RPM, MSRs, battery) are not available inside WSL2.
- **Memory**: `free -b` reflects the memory and swap allocation assigned to the WSL2 VM, not necessarily the total physical RAM installed in the laptop.
- **Storage**: `lsblk` lists Hyper-V `Virtual Disk` (VHDX) devices, and Windows partitions (`/mnt/c`, `/mnt/d`, `/mnt/e`) appear as `drvfs`/9P filesystem mounts. Raw NVMe/SATA controllers and SMART health cannot be queried directly from WSL2 without host-side tooling.
