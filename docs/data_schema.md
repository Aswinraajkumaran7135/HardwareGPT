# HardwareGPT Data Schema & Normalization Specification (Phase 4)

## 1. AI-Ready Response Envelope (`schema_version = "1.0.0"`)

Model: `hardwaregpt.normalization.envelope.AIReadyResponseEnvelope` (`extra="forbid"`, `frozen=True`).

| Field | Type | Description |
| --- | --- | --- |
| `schema_version` | `"1.0.0"` | Explicit contract version for future LLM consumers |
| `tool_id` | `str` | Approved tool identifier executed via `ToolDispatcher` |
| `execution_status` | `"success" \| "rejected" \| "unavailable" \| "permission_denied" \| "error"` | Dispatcher execution outcome, distinct from hardware data availability |
| `observation_timestamp` | `datetime` (UTC) | Timezone-aware UTC timestamp when telemetry was observed |
| `generated_at_utc` | `datetime` (UTC) | Timezone-aware UTC timestamp when the envelope was assembled |
| `data_trust_notice` | `str` | Explicit notice that hardware-derived strings are untrusted telemetry data, not instructions |
| `normalized_data` | `dict \| null` | Serialized `NormalizedHardwareReport` (omitted on failure or extreme size compaction) |
| `evidence` | `tuple[EvidenceFact, ...]` | Validated acyclic provenance DAG matching `normalized_data` |
| `capabilities` | `CapabilitySummary \| null` | 10-item deterministic capability assessment synchronized to `evidence` |
| `limitations` | `tuple[str, ...]` | Hardware boundary and scope disclosures |
| `warnings` | `tuple[str, ...]` | Non-fatal notices including structural truncation / omitted item counts |
| `sanitized_error` | `ToolErrorDetail \| null` | Safe error summary (`code`, `message`) on failure |

### Size Enforcement (`MAX_AI_RESPONSE_BYTES = 65,536` UTF-8 bytes)
- Measured against `len(envelope.model_dump_json().encode("utf-8"))` (actual UTF-8 bytes).
- Never slices serialized JSON directly. Applies structural compaction in stages (runtime mounts -> extra storage items & linked evidence -> detailed evidence -> `normalized_data` -> compact structured error envelope) while maintaining valid JSON, valid `derived_from` / `supporting_fact_ids` references, and scope limitations.

## 2. Standardized Unit Conventions (`src/hardwaregpt/normalization/units.py`)

- **Exact Byte Preservation:** All `NormalizedByteSize` records preserve `raw_bytes: int` alongside:
  - **Binary IEC (`1024^k`):** `binary_kib`, `binary_mib`, `binary_gib`, `binary_tib`
  - **Decimal SI (`1000^k`):** `decimal_kb`, `decimal_mb`, `decimal_gb`, `decimal_tb`
- **Rounding Rules:** Calculations use exact `decimal.Decimal` arithmetic before division and apply deterministic `ROUND_HALF_UP` (2 decimal places by default) only to derived display fields.
- **Numeric Guards:** Rejects `bool`, `NaN`, `Infinity`, `-Infinity`, malformed strings, negative non-negative fields, and values exceeding `MAX_SAFE_NUMERIC_INT` (`10**18`).
- **Frequency vs Transfer Rate:**
  - `NormalizedFrequency` (`hz`, `mhz`, `ghz`) uses SI powers of `1000` (`1 MHz = 10^6 Hz`, `1 GHz = 10^9 Hz`).
  - `NormalizedTransferRate` (`mts`) represents memory transfer rates in `MT/s` only; `MHz` is never converted to `MT/s` without explicit evidence.
- **GPU VRAM Units:** NVIDIA `nvidia-smi` outputs VRAM in MiB (`1024^2` bytes); `convert_mib_to_bytes()` converts `reported_vram_mib` to exact `raw_bytes` and binary/decimal units.
- **Utilization Consistency:** `compute_utilization(used_bytes, total_bytes)` never clamps `used > total` to `100%`; instead it sets `is_consistent=False`, `ratio=None`, `percent=None`, and records an `inconsistency_note`.

## 3. Normalized Component Models (`src/hardwaregpt/normalization/normalizer.py`)

- `NormalizedEnvironment`, `NormalizedCpu`, `NormalizedMemory`, `NormalizedMemoryHardware`, `NormalizedStorage`, `NormalizedGpu`, `NormalizedMotherboard`, `NormalizedBios`, and `NormalizedHardwareReport`.
- Unknown numeric attributes remain `null` (`None`), never `0`.
- Unrequested components in selective CLI sections carry `availability_status="not_inspected"`.
- Empty `physical_gpus` carries `physical_gpu_presence_note` explaining it does not prove the computer has no physical GPU.
- Hardware-derived strings are sanitized via `sanitize_hardware_string()` (strips ANSI CSI/OSC sequences, C0/C1 control chars, Unicode bidirectional controls, collapses whitespace, bounds length to `256` chars, and scrubs accidental sensitive identifier tokens).
