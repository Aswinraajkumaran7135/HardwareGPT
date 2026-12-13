# HardwareGPT Progress Log

## Phase 1 — Foundation, Security Engine & Basic Telemetry
- **Baseline Commit:** `e7e1990`
- **Deliverables:** Modular `hardwaregpt` package, `CommandRunner` with `ALLOWED_COMMANDS` and `shell=False`, Pydantic v2 models, `environment`/`cpu`/`memory`/`storage` inspectors, CLI (`--json`, `--section`), documentation, and `37/37` passing baseline tests.

## Phase 2 — Advanced Hardware Inspection
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`), Python 3.14.4 (`.venv`)
- **Completed Tasks:**
  1. **Editable Package Setup:** Updated `pyproject.toml` with `setuptools` build backend and `hardwaregpt` console script; installed editable in `.venv` (`hardwaregpt` and `python -m hardwaregpt` run without `PYTHONPATH`).
  2. **Security & Privacy Hardening:**
     - Extended `CommandRunner` with bounded `max_output_bytes`, `CommandOutputLimitError`, `CommandUnavailableError`, sensitive-command stderr suppression, and individually approved optional paths (`/usr/sbin/dmidecode`, `/usr/bin/nvidia-smi`, `/usr/lib/wsl/lib/nvidia-smi`).
     - Added `ApprovedPathReader` (`src/hardwaregpt/security/path_reader.py`) with fixed `path_id` registry, symlink containment validation, bounded reads, presence-only `/dev/dxg` checks, and strict exclusion of serial numbers, UUIDs, MAC addresses, and asset tags.
  3. **Extended Models & Shared Parser:**
     - Added `GpuDeviceInfo`, `GpuInfo`, `MemoryModuleInfo`, `AdvancedMemoryInfo`, `MotherboardInfo`, `BiosInfo`, `wsl_paravirtualized` and `virtual_machine` scopes, availability statuses, and `null`-valued unknown numeric fields.
     - Added `src/hardwaregpt/inspectors/lshw_common.py` for single-pass transient `lshw` sanitization shared across Phase 2 inspectors.
  4. **New Inspectors & Selective CLI:**
     - Implemented `gpu.py`, `memory_advanced.py`, `motherboard.py`, and `bios.py`.
     - Updated `cli.py` with `--section {all,env,cpu,memory,storage,gpu,motherboard,bios}` and selective execution for single-section queries.
  5. **Testing & Verification:**
     - Preserved all 37 baseline tests unchanged and added Phase 2 security, mocked native Linux, privacy-leakage, and capability-aware live WSL2 integration tests.
