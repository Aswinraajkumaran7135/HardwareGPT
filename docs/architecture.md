# HardwareGPT Architecture (Phases 1–4)

## Layered Trust & Security Boundary

Phase 3 and Phase 4 place a deterministic validation, policy, normalization, and evidence boundary between Linux system utilities and any future local LLM integration:

```text
Untrusted Request / CLI (--view, --section, --json)
        │
        ▼
ToolDispatcher (tools/dispatcher.py)
  - Payload byte limit (4096 B) & JSON depth check (<= 4)
  - Immutable TOOL_REGISTRY lookup (tools/registry.py)
  - Strict Pydantic input validation (extra="forbid", strict=True)
  - Policy override rejection & PrivilegePolicy check
  - Tool-level timeout budget (_DeadlineRunner) & shared concurrency caps
  - Immutable static handler dispatch (MappingProxyType)
  - Sanitized SecurityAuditLogger (in-memory ring buffer by default)
        │
        ▼
Inspectors & Single-Pass lshw (inspectors/)
        │
        ▼
Normalization & Evidence Layer (normalization/)   [Phase 4]
  - units.py: exact Decimal binary/decimal bytes, Hz/MHz/GHz, MT/s, ratios
  - normalizer.py: untrusted hardware string sanitization & typed models
  - evidence.py: acyclic EvidenceFact DAG & equivalent-scope conflict detection
  - capabilities.py: 10-item deterministic capability assessment
  - summary.py: deterministic non-LLM summary generator
  - envelope.py: AIReadyResponseEnvelope (v1.0.0, <= 64 KiB UTF-8 JSON)
        │
        ▼
Local LLM Integration Layer (llm/)                [Phase 5]
  - config.py: literal 127.0.0.1:11434, conservative 4096-ctx defaults
  - prompts.py & context_budget.py: role separation, tool/turn token+byte budgeting
  - client.py: stdlib http.client (no redirects/proxies, bounded wall-clock deadlines, unload_model)
  - models.py & benchmark.py: strict responses, benchmarks, mock tool probe
        │
        ▼
Bounded AI Orchestration & Grounding Layer (ai/)  [Phase 6]
  - tool_schemas.py: native schemas derived from TOOL_REGISTRY + batch validation
  - orchestrator.py: shared 120s monotonic deadline, max 4 tools, max 3 rounds, bounded keep_alive="60s"
  - grounding.py: EvidenceFact ledger merge, citation provenance checks, 100% Python device rendering
  - evaluation.py: 22-question live evaluation suite & keep_alive benchmark
        │
        ▼
Conversation Memory & Multi-Turn Layer (conversation/) [Phase 7 — Ephemeral Session-Only]
  - session.py & config.py: isolated in-memory sessions (<= 16 sessions, <= 8 turns, <= 32 KiB/session, <= 512 KiB total, epoch locking)
  - resolver.py & topics.py: deterministic pronoun/switch/upgrade resolution + `clarification_required`
  - freshness.py: fact-level freshness + turn-qualified (`t{n}.*`) historical recall
  - context.py & manager.py: <= 256-token compact Round-1 hint & atomic session state updates
        │
        ▼
Local Browser Presentation Layer (ui/) [Phase 8–9 — Optional `hardwaregpt[ui]`, Loopback 127.0.0.1:8501]
  - launcher.py: strict 127.0.0.1:8501, CORS+XSRF, telemetry=false, dark theme flags, strips STREAMLIT_* overrides
  - assets.py: bundled static microchip SVG logo & data-URI favicon (0 external requests)
  - services.py & session_state.py: HardwareGPTService adapter (hybrid routing + structured presentation enabled), per-session <= 128 KiB cache, two-step pending submission guard
  - theme.py, chat.py, dashboard.py, diagnostics.py: newline-preserving XSS sanitization, welcome->chat immediate transition, SpecCardItem rendering, 10 pages, honest footer
```

## Least-Privilege Policy & Platform Resource Limits

- **Permission Categories (`security/privilege.py`)**:
  - `unprivileged_read_only`: Allowed for unprivileged Linux utilities and non-identifying sysfs paths.
  - `restricted_privileged`: Permitted only as non-escalating unprivileged reads; tools degrade to `unavailable`/`permission_denied` when `/dev/mem` or restricted DMI nodes are inaccessible.
  - `prohibited`: Always rejected (`sudo`, shells, arbitrary commands, root execution, serials/UUIDs/MACs/credentials/user files).
- **Platform Resource Limit Notes**:
  - Subprocess output and wall-clock timeouts are enforced via `selectors` + `os.killpg` without using `preexec_fn` (which is unsafe in multithreaded Python processes).
  - Linux `RLIMIT_AS` / `RLIMIT_CPU` via `preexec_fn` are intentionally avoided in favor of `start_new_session=True`, streaming byte limits, short timeouts, and `BoundedSemaphore` concurrency capping.

## Future Privileged Helper Architecture (Design Only — Not Implemented in Phase 3)

If future phases require restricted bare-metal hardware telemetry (such as full SMBIOS DIMM tables on native Linux or Windows host-bridge telemetry) without running HardwareGPT as root:
1. **Isolated Helper Boundary:** A separate, unprivileged-facing local daemon/helper (e.g., a root-owned systemd socket service on native Linux or a signed Windows host service for WSL2) exposing **only fixed, read-only RPC operations** (never arbitrary command strings or raw `/dev/mem` dumps).
2. **Authentication & Authorization:** Peer credential verification (`SO_PEERCRED` UID/PID checks over Unix domain sockets or mutual token/ACL checks) combined with explicit per-operation policy consent from the user.
3. **Output Sanitization:** The helper itself must strip serial numbers, UUIDs, asset tags, and MAC addresses before returning typed JSON to the unprivileged HardwareGPT process.
4. **Phase 3 Status:** Documented only — no privileged helper, systemd unit, setuid binary, or sudoers rule is created or activated in Phase 3.
