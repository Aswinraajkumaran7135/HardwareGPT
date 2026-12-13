# HardwareGPT Evidence & Provenance Model (Phase 4)

## 1. EvidenceFact Model (`src/hardwaregpt/normalization/evidence.py`)

Every normalized hardware claim can be traced through immutable `EvidenceFact` records:

- **`fact_id`**: Stable deterministic identifier within a response (e.g., `environment.scope`, `cpu.model_name`, `memory.guest.total_bytes`, `memory.guest.total_gib`, `gpu.virtual.0.name`).
- **`fact_kind`**:
  - `directly_observed`: Value observed directly from an allow-listed Linux utility or approved sysfs path.
  - `derived`: Deterministically computed from one or more existing facts (must declare non-empty `derived_from` pointing to existing `fact_id`s).
  - `unknown`: Attribute could not be determined from available output (`value=None`).
  - `unavailable`: Hardware metadata is not exposed in the current environment/privilege tier (`value=None` with limitation reason).
  - `conflicting`: Multiple sources reported differing non-null values for the exact same `(component, attribute, unit, scope)`.
- **`availability_status`**: `"available" | "partial" | "unavailable" | "unknown" | "not_inspected" | "not_applicable"`.
- **`observation_timestamp`**: Strictly timezone-aware UTC timestamp (`offset == 00:00`), kept distinct from envelope `generated_at_utc`.

## 2. Graph Integrity Rules (`validate_evidence_graph`)

1. **Uniqueness:** Duplicate `fact_id`s within an evidence collection raise `ValueError`.
2. **Referential Integrity:** Every ID in `derived_from` and every ID in `CapabilityItem.supporting_fact_ids` must exist in the response's `evidence` tuple.
3. **Acyclic DAG:** Three-color DFS cycle detection rejects self-references and circular `derived_from` chains.
4. **No Fabricated Provenance:** Unavailable or unknown fields never carry `fact_kind="directly_observed"`, and no confidence percentages are fabricated.

## 3. Scope-Aware Conflict Detection (`detect_equivalent_conflicts`)

Facts are compared **only** when `(component, attribute, unit, scope)` all match:
- WSL guest memory (`free -b`, `scope="wsl_virtual_guest"`) is **never** flagged as conflicting with physical host RAM (`dmidecode`, `scope="native_linux_host"`).
- Virtual disk capacity (`Virtual Disk`, `scope="wsl_virtual_guest"`) is never conflated with physical SSD capacity.
- When equivalent facts disagree across sources, a `conflicting` fact preserves both values in `conflict_details` without arbitrarily selecting one as authoritative.

## 4. Capability Assessment (`src/hardwaregpt/normalization/capabilities.py`)

`assess_capabilities()` produces 10 deterministic `CapabilityItem` records:
1. `cpu_inspection`
2. `guest_memory_inspection`
3. `physical_ram_module_inspection`
4. `max_ram_capacity_inspection`
5. `storage_inspection`
6. `gpu_detection`
7. `physical_gpu_identification`
8. `gpu_memory_inspection`
9. `motherboard_identification`
10. `bios_inspection`

Each item reports `availability_status`, verified `supporting_fact_ids`, `scope`, `limitations`, and `unavailable_reason`. Selective requests mark uninspected capabilities as `not_inspected`, and no speculative upgrade recommendations are generated.
