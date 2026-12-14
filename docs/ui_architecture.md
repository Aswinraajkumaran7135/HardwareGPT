# Phase 8 UI Architecture (`src/hardwaregpt/ui/`)

HardwareGPT Phase 8 implements a thin, local-only Streamlit presentation layer over the validated Phase 1–7 backend without duplicating hardware inspection logic or AI orchestration pipelines.

## 1. Layering and Backend Reuse

```text
Browser (http://localhost:8501 -> 127.0.0.1:8501)
   │  (Streamlit WebSocket / XSRF + CORS enabled)
   ▼
src/hardwaregpt/ui/
   ├── launcher.py        ── Loops back strictly to 127.0.0.1:8501, strips STREAMLIT_* overrides
   ├── app.py & navigation ── 10-page routing; zero auto-inspections or auto-LLM calls
   ├── session_state.py   ── Per-browser-session handle, <=8 turns / <=32 KiB chat, <=128 KiB total cap
   ├── theme.py           ── Static dark-first CSS + plain-text HTML/SVG/Markdown sanitizer
   ├── chat.py            ── AI Assistant Q&A + Evidence & Provenance viewer + duplicate/reset guards
   ├── dashboard.py       ── Pages 2–8 (System Overview, CPU, Memory, Storage, GPU, Motherboard, BIOS)
   ├── diagnostics.py     ── Security & Diagnostics + About pages
   └── services.py        ── HardwareGPTService adapter (thread-safe guards + PII filtering)
          │
          ├──► ToolDispatcher / TOOL_REGISTRY (Phase 1–4 read-only inspection & EvidenceFact DAG)
          └──► ConversationManager -> HardwareAssistantOrchestrator -> OllamaClient (Phase 5–7)
```

- **No Direct Shell or Filesystem Calls:** UI modules never import `subprocess`, call OS binaries, or read `/sys` directly; every hardware telemetry fetch flows through `HardwareGPTService.inspect_dashboard_section()` -> `ToolDispatcher.dispatch()` -> `normalize_hardware_snapshot()` -> `assess_capabilities()`.
- **Global `@st.cache_resource` Boundary:** Only the stateless `HardwareGPTService` coordinator (holding locks and `ConversationManager` store) is shared across reruns; all `DashboardObservationBundle` caches, `UIDisplayTurn` transcripts, and `session_handle` IDs live strictly inside each browser tab's `st.session_state`.

## 2. Optional Packaging & Dependency Pinning

- Defined under `[project.optional-dependencies] ui = ["streamlit==1.68.0"]` in `pyproject.toml`.
- Exact tested dependency versions (33 newly added packages in `.venv`, 44 packages total) are recorded in `requirements-ui.lock`.
- Base CLI modes (`hardwaregpt`, `--ask`, `--chat`, `--view`, `--llm-*`) preserve full functionality without requiring Streamlit to be imported unless `--ui` or `hardwaregpt-ui` is invoked.

## 3. Session Memory & Freshness Policy

- **Manual Refresh Trigger:** Navigating between pages never runs hardware tools or AI calls. Dashboard pages begin in `[NOT INSPECTED]` state until the user clicks the section's inspect/refresh button.
- **Selective Section Dispatch:** Component pages call narrow tools (`get_cpu_info`, `get_memory_info` + `get_memory_hardware_info`, `get_storage_info`, `get_gpu_info`, `get_motherboard_info`, `get_bios_info`); `System Overview` invokes `get_hardware_snapshot`.
- **Stale Threshold & Error Retention:** Dynamic telemetry older than `60s` (`UIConfig.dynamic_stale_seconds`) is labeled `[STALE]` with UTC timestamp and age in seconds. If a manual refresh fails, prior cached bundles are retained with `is_stale_retained=True` and labeled `[HISTORICAL]` alongside the sanitized error notice.
- **Combined Memory Bounds (`enforce_combined_frontend_bounds`):**
  - Display transcript capped at `8` turns and `32,768` UTF-8 bytes.
  - Combined frontend session state (`display_turns` + `dashboard_cache`) capped at `131,072` UTF-8 bytes (`128 KiB`); oldest non-overview sections and oldest turns are deterministically evicted without corrupting JSON structures.
  - Note: Serialized UTF-8 byte caps bound JSON payload retention and do not measure Python interpreter heap RSS directly.

## 4. Duplicate Submission, Rerun Replay & Deadlines

- `_SessionRequestGuard` inside `HardwareGPTService` attaches a per-session `threading.Lock`, `in_flight` flag, recent `submission_token` deduplication ring (size 32), and `session_epoch` comparison before and after `ConversationManager.handle_turn()`.
- Replayed reruns with the same token or concurrent requests in the same browser session are rejected before reaching `OllamaClient`.
- If a session is reset/expired mid-request (`epoch_changed=True`), stale results are discarded instead of polluting reset UI state.
- CPU inference runs synchronously; clicking Cancel in-flight mid-generation cannot halt Ollama C++ server generation immediately (documented client-side HTTP cancellation boundary).

## 5. Phase 9 UI/UX, Structured Presentation & Streamlit Caveats

- **Original Branding (`ui/assets.py`):** Locally bundled microchip SVG (`HARDWAREGPT_LOGO_SVG`) + data-URI favicon (`HARDWAREGPT_FAVICON_DATA_URI`) with zero external fonts, CDNs, or network requests.
- **Immediate Welcome Transition (`ui/chat.py`, `session_state.py`):** Uses a two-stage pending-prompt state (`KEY_PENDING_PROMPT` + `KEY_PENDING_TOKEN` -> immediate `st.rerun()`) so the welcome screen & 6 suggested cards disappear before execution runs, showing the right-aligned user bubble, disabled chat input, and honest spinner immediately.
- **Multiline Sanitization & `StructuredAnswerPresentation` (`ui/theme.py`, `ai/presentation.py`):** `sanitize_multiline_hardware_string()` preserves paragraphs and bullets while stripping ANSI/Bidi/HTML/SVG/Markdown images & links; `SpecCardItem` strips translate internal tokens (`wsl_virtual_guest`) into plain-English labels.
- **Streamlit Platform Limitations:**
  - `.stAppDeployButton` CSS hides the Deploy button while keeping Streamlit's `⋮` Main Menu visible.
  - **Dual Dark/Light Theme Support (`.streamlit/config.toml`, `ui/launcher.py`):** Configured Streamlit's native `[theme.dark]` (`#0E1117` / `#161B22` / `#3B82F6`) and `[theme.light]` (`#FFFFFF` / `#F6F8FA` / `#2563EB`) palettes without pinning a rigid `base` override, with `hardwaregpt --ui --theme {auto,dark,light}` defaulting to `auto` so users retain full runtime `⋮ -> Settings -> System / Light / Dark` switching while preserving explicit CLI overrides when needed.
  - Streamlit natively manages `st.chat_input` bottom docking and rerun scrolling without arbitrary JavaScript injection.
