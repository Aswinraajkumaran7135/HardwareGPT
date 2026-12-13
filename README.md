# HardwareGPT — AI-Powered Linux Hardware Assistant

HardwareGPT is a modular, security-first Python assistant for inspecting Linux hardware safely and deterministically.

- **Phase 1**: Read-only telemetry foundation, allow-listed `CommandRunner`, Pydantic v2 models, and WSL2 boundary modeling.
- **Phase 2**: Editable installation, `ApprovedPathReader`, single-pass sanitized `lshw`, GPU detection, advanced RAM slot inspection, motherboard & BIOS inspection, and privacy filtering.
- **Phase 3**: Untrusted-input security boundary (`TOOL_REGISTRY`, `ToolDispatcher`), streaming subprocess bounds, `dir_fd` + `O_NOFOLLOW` sysfs reads, `PrivilegePolicy`, and ephemeral `SecurityAuditLogger`.
- **Phase 4**: Deterministic hardware data normalization, binary/decimal/frequency/MT/s unit conversion, `EvidenceFact` provenance DAG, 10-capability assessment, deterministic non-LLM summaries, and a UTF-8 size-bounded `AIReadyResponseEnvelope` (`schema_version="1.0.0"`).

## Quick Start (WSL2 Ubuntu)

```bash
# Existing Phase 1-3 CLI views (unchanged default behavior)
.venv/bin/hardwaregpt
.venv/bin/python -m hardwaregpt --json
.venv/bin/hardwaregpt --section gpu
.venv/bin/hardwaregpt --list-tools

# Phase 4 views (all routed through PrivilegePolicy + ToolDispatcher)
.venv/bin/hardwaregpt --view summary
.venv/bin/hardwaregpt --view capabilities
.venv/bin/hardwaregpt --view capabilities --json
.venv/bin/hardwaregpt --view evidence
.venv/bin/hardwaregpt --view evidence --json
.venv/bin/hardwaregpt --view ai-envelope
.venv/bin/hardwaregpt --section cpu --view capabilities

# Run full automated test suite
.venv/bin/pytest
```

Note: `--list-tools` cannot be combined with `--view` (other than `standard`) or `--section` (other than `all`).

## Documentation

- [Architecture](docs/architecture.md)
- [Data Schema & Units](docs/data_schema.md)
- [Evidence & Provenance Model](docs/evidence_model.md)
- [Security Controls](docs/security.md)
- [Threat Model](docs/threat_model.md)
- [Progress Log](docs/progress.md)
