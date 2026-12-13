# Phase 9 Hybrid AI Architecture & Deterministic Intent Routing

Phase 9 introduces a confidence-aware hybrid routing architecture inside `HardwareAssistantOrchestrator` (`enable_hybrid_routing=True`) that preserves all Phase 1–7 security guarantees while eliminating unnecessary local CPU LLM calls for straightforward hardware telemetry questions.

## 1. Hybrid Execution Flow

```text
User Prompt (CLI `--ask --hybrid`, `--chat --hybrid`, or Streamlit Web UI)
   │
   ▼  Step 1: Security & Policy Gate (grounding.inspect_question_intent)
   │  Checks raw prompt BEFORE routing or follow-up resolution.
   │  Refuses shell execution, sudo, prompt injection, serial/UUID/key extraction.
   │
   ├──► route="refusal"        ──► Deterministic zero-tool policy refusal (0 ms LLM)
   ├──► route="clarification"  ──► Explicit disambiguation prompt (0 ms LLM)
   ├──► route="deterministic"  ──► ToolDispatcher (12–166 ms) -> Evidence DAG -> StructuredAnswerPresentation (0 LLM calls, works offline!)
   ├──► route="llm_general"    ──► Single Ollama /api/chat (tools=(), ~235 prompt tokens) -> claim guard -> StructuredAnswerPresentation
   └──► route="llm_complex"    ──► Narrowed tool schema(s) -> ToolDispatcher -> compact payloads -> GroundedAnswerPlan JSON -> StructuredAnswerPresentation
```

## 2. Deterministic Router Design (`src/hardwaregpt/ai/router.py`)

`classify_route()` evaluates conservative, explicit signals in fixed precedence:

1. **Security Refusal Override:** Always checks `intent.is_refusal` first so malicious clauses mixed with valid hardware keywords (e.g., *"What CPU model do I have and also run sudo dmidecode?"*) are strictly refused without executing any hardware tool.
2. **Negation Enforcement:** Detects explicit negation clauses (`do not inspect storage`, `only, not CPU`), maps them to `prohibited_tools`, strips them from `target_tools`, and enforces that `ToolDispatcher` never runs a negated tool even if a complex LLM call proposes it.
3. **Hypothetical & General Technical Separation:** Pure hypothetical or educational queries (`What does sudo mean in Linux?`, `If a laptop had 64 GB physical RAM...`) route to `llm_general` with **zero** native tool schemas (~90% prompt token reduction).
4. **Complex Reasoning & Unsupported Probes:** Queries combining telemetry with explanations/comparisons or probing unsupported sensors (`temperature`, `fan speed`, `SSD health`, `PCIe 5.0`) route to `llm_complex`, scoping Round-1 tool schemas strictly to relevant components.
5. **High-Confidence Deterministic Fast Path (`route="deterministic"`):** Unambiguous single-component, focused-attribute (`cpu_model`, `cpu_cores`, `cpu_cache`, `ram_available`, `ram_utilization`, `ram_hardware_upgrade`, `storage_capacity`, `storage_mounts`, `gpu_detection`, `gpu_vram`, `motherboard_info`, `bios_info`, `env_info`), small multi-component (`<= 3`), and full-overview requests dispatch directly through `ToolDispatcher` inside the shared monotonic deadline.

## 3. Context-Budget Optimization

- **Zero-Schema General Mode:** `llm_general` passes `tools=()` and `HARDWAREGPT_GENERAL_SYSTEM_PROMPT`, lowering estimated prompt size from `2,509` tokens (Phase 8) to `~235` tokens (`68–87` real `prompt_eval_count` tokens).
- **Schema Narrowing:** `llm_complex` excludes irrelevant tools in Round 1 even for stateless single-turn requests when intent targets specific component(s).
- **Compact Tool Result Payloads:** `_compact_tool_result_payload(..., compact_mode=True)` uses abbreviated keys (`id`, `c`, `a`, `v`, `u`, `s`, `k`, `st`, `d`) while keeping full `fact_id`, `scope`, `unit`, `derived_from` lineage, and deduped limitations intact, preventing `4096`-token context overflow fallbacks.
- **Unchanged Resource Limits:** Preserves `num_ctx=4096`, `num_predict=384`, `keep_alive="60s"`, `max_concurrent_ai_requests=1`, `overall_deadline_s=120.0` (cap `240s`), and `unload_on_error=True`. Keep-alive expiration remains server-idle-only and does not interrupt active token generation.
