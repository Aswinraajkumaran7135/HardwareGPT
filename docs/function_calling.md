# Native AI Function Calling Architecture (Phase 6)

HardwareGPT Phase 6 integrates Ollama native function calling (`/api/chat` with `tools`) strictly through the Phase 3 approved tool registry (`TOOL_REGISTRY`) and `ToolDispatcher`, without exposing arbitrary shell commands, file paths, or privilege escalation.

## 1. Schema Derivation (`src/hardwaregpt/ai/tool_schemas.py`)

Native tool definitions sent to Ollama are generated dynamically from `TOOL_REGISTRY`:

- **Approved tools only (9 tools)**:
  - `get_environment_info`
  - `get_cpu_info`
  - `get_memory_info`
  - `get_memory_hardware_info`
  - `get_storage_info`
  - `get_gpu_info`
  - `get_motherboard_info`
  - `get_bios_info`
  - `get_hardware_snapshot`
- Parameter schemas are derived directly from each tool's strict Pydantic `input_model` with `"additionalProperties": false`.
- Already-executed tools are excluded from subsequent rounds within a request to avoid redundant schema tokens and duplicate tool calls.

## 2. Pre-Execution Batch Validation

Whenever the model emits `tool_calls`, `validate_tool_call_batch(...)` validates the **entire batch** before executing **any** tool call:

1. **Proposal Cap (`max_tool_proposals = 8`)**: Counts all proposed calls (including invalid and duplicate proposals) across all orchestration rounds.
2. **Immutable Registry Check**: Rejects any tool name not present in `TOOL_REGISTRY`.
3. **Argument Validation**: Enforces UTF-8 byte limits, JSON nesting depth checks, policy-override key blocking (`executable`, `shell`, `sudo`, `path`, `command`), and strict Pydantic validation (`extra="forbid"`).
4. **Mandatory Snapshot Limitations**: Forces `include_limitations=True` for `get_hardware_snapshot` regardless of model-proposed arguments.
5. **Deduplication & Overlap Suppression**: Deduplicates canonical `(tool_id, canonical_args)` across rounds and within the batch, and suppresses overlapping component tools when `get_hardware_snapshot` is already approved or executed.
6. **Execution Cap (`max_tool_executions = 4`)**: Bounds actual dispatches per question independently from proposal counts.

## 3. Bounded Monotonic Orchestration (`src/hardwaregpt/ai/orchestrator.py`)

```
User question
  → sanitize & intent boundary check (allow benign education, refuse unsafe commands/secrets)
  → acquire global AI semaphore (max 1 concurrent) bounded by remaining 120s deadline
  → context budget verification (system + messages + native tools + num_predict <= 4096)
  → Ollama `/api/chat` (`keep_alive` bounded `<= 300s`, default `60s`; non-interfering unload within remaining deadline on error)
  → validate_tool_call_batch()
  → ToolDispatcher.dispatch(..., timeout_budget_seconds=remaining)
  → normalize_tool_outputs() -> verified EvidenceFact ledger + CapabilitySummary
  → JSON GroundedAnswerPlan (no tools advertised) OR deterministic fallback (zero extra LLM calls)
  → validate_and_render_answer() -> AskResponseEnvelope bounded <= 64 KiB UTF-8
```

### Hard Bounds (`OrchestrationConfig`)

| Setting | Default | Maximum Allowed | Purpose |
| --- | --- | --- | --- |
| `overall_deadline_s` | 120.0s | 240.0s | Shared monotonic end-to-end budget |
| `max_tool_proposals` | 8 | 16 | Caps total model proposals including bad/duplicate calls |
| `max_tool_executions` | 4 | 9 | Caps actual `ToolDispatcher` executions per question |
| `max_orchestration_rounds` | 3 | 6 | Prevents recursive/infinite tool loops |
| `max_concurrent_ai_requests` | 1 | 1 | Protects ~7.59 GiB WSL RAM from parallel CPU inference |
| `num_ctx` | 4096 | 8192 | Context window including tools + evidence + reserved output |
| `num_predict` | 384 | 1024 | Reserved output generation budget |
| `keep_alive` | `"60s"` | 300s | Bounded model residency (explicitly unloaded on errors) |
