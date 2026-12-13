# Phase 7 Conversation Memory Architecture

HardwareGPT Phase 7 adds session-only, bounded, strictly isolated in-memory conversation management under `src/hardwaregpt/conversation/` while routing every live hardware query through the existing Phase 6 orchestrator, immutable `TOOL_REGISTRY`, `ToolDispatcher`, and deterministic Python grounding renderer.

## 1. Ephemeral In-Memory Session Lifecycle (`session.py`, `config.py`)

- **No Persistent Storage**: Sessions, turns, topics, and historical hardware snapshots live strictly in process memory (`SessionStateSnapshot`). Zero SQLite, Redis, vector DBs, RAG stores, or profile files are written to disk.
- **Global & Per-Session Bounds (`ConversationConfig`)**:
  - `max_retained_turns`: `8` turns per session.
  - `max_session_bytes`: `32,768` serialized UTF-8 JSON bytes per session.
  - `max_active_sessions`: `16` concurrent active sessions globally.
  - `max_total_memory_bytes`: `524,288` bytes (`512 KiB`) global serialized limit across all active sessions.
  - `session_ttl_seconds`: `1800.0` seconds (`30` minutes monotonic inactivity TTL).
  - `clarification_ttl_seconds`: `300.0` seconds (`5` minutes pending clarification expiry).
- **Important Memory Accounting Caveat**: Serialized UTF-8 JSON byte caps bound stored Pydantic structures deterministically and are **not** exact measurements of Python heap overhead or OS RSS process memory.
- **Process Clearing Limitation**: `/reset`, `/exit`, `EOF`, `Ctrl+C`, and session expiration drop Python state references cleanly, which frees application state but does **not** guarantee forensic erasure of OS RAM pages or immediate eviction of Ollama's internal KV/runner buffers (Ollama unloads naturally after `keep_alive="60s"` expires without shutting down a shared daemon).

## 2. Concurrency, Lock Ordering, and Atomic Commits (`session.py`, `manager.py`)

Lock hierarchy prevents deadlocks strictly: `_store_lock` is never acquired inside slow orchestration, and external I/O never holds `_store_lock`:

1. `begin_turn_reservation()` acquires the session's per-session `threading.RLock`, increments `active_requests` under `_store_lock`, and snapshots the current committed `SessionStateSnapshot` and `session_epoch`.
2. **Active Eviction Protection**: Expired or oldest-idle eviction only considers sessions with `active_requests == 0`; an active session is never silently evicted while processing a request.
3. **Reset / Close / Timeout Invalidation**: `reset_session()` and `close_session()` acquire only `_store_lock`, increment `session_epoch` immediately, and mark closed state. `commit_turn_state()` aborts without updating if `time.monotonic() >= deadline_mono`, `sess.closed` is `True`, or `sess.state.session_epoch != reserved_epoch`. Once closed, a session cannot be resurrected.

## 3. Deterministic Topic Tracking & Clarification (`topics.py`, `resolver.py`)

- **11-Topic Ontology**: `cpu`, `memory`, `memory_hardware`, `storage`, `gpu`, `motherboard`, `bios`, `environment`, `general_technical`, `multi_topic`, `ambiguous`.
- **Poisoning Immunity**: Turns ending in `refused`, `error`, rejected tool calls, or unresolved ambiguity never modify `active_topic`, `recent_topics`, or retained historical observations. Explicit topic changes immediately override stale topics.
- **Domain Distinctions**:
  - GPU VRAM / GPU memory (`"How much memory does it have?"` when GPU is active) resolves strictly to `gpu`, never `memory`.
  - GPU cores vs CPU cores, guest memory vs physical RAM modules/upgrade compatibility, and storage capacity vs free filesystem space remain strictly separated.
- **Dedicated `clarification_required` Status**: When multiple plausible referents remain (e.g., `"Can I upgrade it?"` after `"Tell me about my CPU and RAM"`), `ConversationManager` stores only sanitized `PendingClarification(candidates, original_focus, is_upgrade_question, created_mono)` without raw prompts and returns `answer_status="clarification_required"`. Selecting a candidate (`"RAM"`), issuing a new unrelated question (supersession), `/reset`, closure, or TTL expiration clears pending clarification. Optional LLM-assisted resolution is disabled by default (`enable_llm_assisted_resolver=False`).

## 4. Freshness & Historical Provenance (`freshness.py`)

- **Fact-Level Freshness**: Individual `EvidenceFact` attributes are classified as `dynamic` (`memory.guest.*`, `storage.fs.*`, `cpu.frequency`, `cpu.logical_cpus`, GPU driver/`/dev/dxg`), `stable` (`cpu.model_name`, `motherboard.*`, `bios.*`, `memory_hardware.*`), `unavailable`, `historical`, or `conflicting`.
- **Fresh-First Current Queries**: Every current hardware question triggers fresh approved `ToolDispatcher` inspection via `HardwareAssistantOrchestrator`. If fresh inspection fails, HardwareGPT returns an error/unavailable result rather than silently substituting stale history.
- **Turn-Qualified Historical Recall**: Stored `HistoricalObservationRecord` entries qualify `fact_id` and `derived_from` chains with `t{turn_index}.` (e.g., `t1.memory.guest.available_gib` -> `t1.memory.guest.available_bytes`), preventing cross-turn collisions and dangling references. If an explicitly requested earlier turn was evicted or reset, HardwareGPT reports that it is no longer retained without substituting a newer turn.

## 5. Interactive CLI (`hardwaregpt --chat`)

- Starts a read-only interactive session using local commands parsed strictly before Ollama: `/help`, `/reset`, `/context`, `/exit` (`/quit`), plus clean handling of empty lines, unknown slash commands, `EOF`, `Ctrl+C`, and offline/timed-out Ollama states.
- Single-turn `hardwaregpt --ask "..."` remains 100% stateless across separate CLI invocations.
