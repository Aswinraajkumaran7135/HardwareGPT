# Phase 7 Context Management & Budgeting

HardwareGPT Phase 7 operates strictly within the existing `qwen2.5:3b` **`num_ctx=4096`** context window and **`num_predict=384`** reserved output budget without modifying model weights, context limits, or external Ollama server defaults.

## 1. Bounded Conversation Context (`conversation/context.py`)

Full conversation transcripts are **never** replayed to Ollama. Before each LLM-backed turn:

1. Deterministic `resolve_follow_up()` identifies resolved topics (`cpu`, `memory`, `memory_hardware`, `storage`, `gpu`, etc.) without issuing extra inference calls.
2. `build_compact_conversation_context()` emits a compact, non-authoritative metadata note capped strictly at **`256` estimated tokens** (`ConservativeTokenEstimator`), containing only `resolved_components`, `previous_active_topic`, up to 3 `recent_topics`, and `resolution_kind`.
3. `HardwareAssistantOrchestrator.ask()` attaches this compact hint **only on Round 1** (tool selection) and **drops it on Round 2+** once verified `ToolDispatcher` outputs arrive, avoiding unnecessary inflation alongside tool result payloads inside `4096` tokens.

## 2. Oldest-First Eviction (`evict_session_state_to_bounds`)

Session state size (`<= 32,768` UTF-8 bytes) and turn count (`<= 8` retained turns) are bounded deterministically:
- Excess turns above `8` are popped FIFO (oldest turn removed first).
- If serialized UTF-8 byte size still exceeds `32,768` bytes, oldest `ConversationTurn` summaries are evicted first, followed by oldest `HistoricalObservationRecord` components.
- JSON structures are never sliced/truncated mid-string; derived facts inside historical components always retain valid turn-qualified `derived_from` parents.

## 3. Overflow Prevention & Context Validation (`llm/context_budget.py`, `ai/orchestrator.py`)

`verify_chat_request_budget()` validates the full serialized request before **every** Ollama HTTP call, accounting for:
- Trusted system instructions
- Original + compact conversation context metadata
- Native `TOOL_REGISTRY` schemas
- Assistant `tool_calls` and compact `role="tool"` evidence payloads (excluding hostnames and `/mnt/...` Windows paths)
- Message/tool template overhead + reserved `num_predict=384` output tokens

When a Round 2+ payload + tools approaches `4096` tokens (`ContextBudgetError`), orchestration first sheds native tool schemas for a JSON-only planning turn, and if still tight, **prevents context overflow cleanly** via deterministic Python evidence rendering (`is_deterministic_fallback=True`) rather than allowing Ollama to silently truncate system rules or hardware scope limitations.
