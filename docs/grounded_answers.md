# Evidence-Grounded Answers & Deterministic Rendering (Phase 6)

HardwareGPT treats all LLM outputs as **untrusted proposals**. While the model selects tools and proposes a `GroundedAnswerPlan` (`answer_kind`, `cited_fact_ids`, optional `general_explanation`), **Python retains full control over factual rendering and security**.

## 1. Complete Evidence Coverage (`src/hardwaregpt/normalization/normalizer.py`)

Phase 6 expanded `EvidenceFact` emission across all eight inspected hardware categories (`environment`, `cpu`, `memory`, `memory_hardware`, `storage`, `gpu`, `motherboard`, `bios`):

- Every device-specific value exposed to AI answers has a stable deterministic `fact_id` (e.g. `cpu.model_name`, `memory.guest.total_gib`, `gpu.physical.0.vram_mib`, `motherboard.manufacturer`).
- All unit-converted, percentage, and GiB values are marked `fact_kind="derived"` with explicit `derived_from` source references (e.g. `memory.guest.total_gib` → `("memory.guest.total_bytes",)`).
- Unobserved (`None`) or unrequested (`not_inspected`) hardware components never fabricate facts or represent missing capacity as `0`.

## 2. Deterministic Validation & Rendering (`src/hardwaregpt/ai/grounding.py`)

`validate_and_render_answer(...)` enforces:

1. **Citation Verification**: Every `fact_id` cited by `GroundedAnswerPlan` must exist in the verified `EvidenceFact` ledger produced during the current request. Non-existent or dangling IDs are rejected with warnings.
2. **Topic Relevance Check**: Valid citations from irrelevant hardware components (e.g., citing `memory.guest.total_gib` when asked *"What processor do I have?"*) are detected and replaced with verified relevant evidence from the requested topic.
3. **Derived Provenance Expansion**: Any cited derived fact automatically pulls in its `derived_from` source observations into `AskResponseEnvelope.verified_facts`.
4. **Structural Prose Protection**: When device telemetry is inspected (`inspected_set` non-empty), `general_explanation` and `summary_note` free-text fields from the model are never appended to the device answer and trigger explicit warnings if they assert device-specific claims. Even on `general_technical` responses (`not inspected_set`), any `general_explanation` or `summary_note` making device-specific claims (including non-numeric assertions such as *"Your laptop supports additional RAM"*, *"Your computer has a dedicated graphics card"*, *"Your physical SSD is healthy"*, or *"Your BIOS is outdated"*) is rejected and replaced with a deterministic disclaimer.
5. **Privacy Filtering for LLM Context**: Hostnames (`environment.hostname`) and Windows host drive mount paths (`windows_host_drive` / `/mnt/...`) are excluded from LLM tool-result context messages and masked in `--ask` storage output.
6. **100% Python Device Rendering**: Device facts, units, scopes, and WSL limitations are formatted exclusively in Python from verified `EvidenceFact` values and `NormalizedHardwareReport` structures.

## 3. Mandatory WSL2 Hardware Scope Rules

Inside WSL2, deterministic templates enforce explicit distinctions:

- **Memory**: `memory.guest.*` reflects WSL2 guest allocation (`wsl_virtual_guest`), not physical host RAM.
- **CPU**: Logical CPUs/topology reflect WSL2 virtual guest exposure, not automatically physical host core layout.
- **Storage**: Virtual block disks and ext4 VHDX mounts (`wsl_virtual_root`) do not reflect physical SSD/NVMe hardware capacity or health.
- **GPU**: `Microsoft Basic Render Driver` is labeled as virtual/paravirtual (never a physical GPU). `/dev/dxg` indicates paravirtualization support, not specific GPU hardware identity. Empty `physical_gpus` does not claim physical absence.
- **Motherboard / BIOS / Upgrade Compatibility**: Missing SMBIOS/DMI tables do not indicate physical absence, and RAM upgrade compatibility cannot be verified without physical slot and capacity evidence.

## 4. Fallback Guarantees

If Ollama returns malformed JSON, violates schema constraints, runs out of context headroom after tool collection, or times out:

- No retry loop or secondary LLM call is triggered.
- Already-collected verified hardware observations are normalized and rendered deterministically with `is_deterministic_fallback=true` and an explicit warning.
- If Ollama is unreachable before any tools run, `--ask` fails closed with `answer_status="error"` (`OllamaUnavailableError`) and reminds the user that deterministic CLI commands (`hardwaregpt`, `hardwaregpt --view summary`) work completely offline.
