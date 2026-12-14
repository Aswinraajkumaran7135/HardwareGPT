# HardwareGPT Progress Log

## Phase 1 — Foundation, Security Engine & Basic Telemetry
- **Commit:** `e7e1990`
- **Summary:** Core package structure, `CommandRunner` (`shell=False`, allow-list), Pydantic v2 models, `environment`/`cpu`/`memory`/`storage` inspectors, CLI, documentation, and `37/37` passing baseline tests.

## Phase 2 — Advanced Hardware Inspection
- **Commit:** `d281d8a`
- **Summary:** Editable `.venv` installation, `ApprovedPathReader`, single-pass sanitized `lshw`, `gpu`/`memory_advanced`/`motherboard`/`bios` inspectors, WSL2 vs physical hardware boundary handling, privacy filtering, and `68/68` passing tests.

## Phase 3 — Advanced Security and Privilege Management
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`), Python 3.14.4 (`.venv`)
- **Completed Tasks:**
  1. **Security Audit & Subprocess Hardening:**
     - Upgraded `CommandRunner` (`command_runner.py`) to enforce `max_output_bytes` during execution via non-blocking `Popen` + `selectors` streaming reads, terminate process groups cleanly via `start_new_session=True` + `os.killpg` (without `preexec_fn`), cap concurrency with `BoundedSemaphore`, and disable automatic retries.
  2. **Filesystem & TOCTOU Hardening:**
     - Strengthened `ApprovedPathReader` (`path_reader.py`) with `O_NOFOLLOW | O_CLOEXEC` and `os.fstat(fd)` regular-file validation to prevent check-then-open symlink swaps and FIFO blocking.
  3. **Least-Privilege Policy & Structured Audit Logging:**
     - Added `PrivilegePolicy` (`security/privilege.py`) defining `unprivileged_read_only`, `restricted_privileged`, and `prohibited` tiers and rejecting root execution or escalation.
     - Added `SecurityAuditLogger` (`security/audit_log.py`) recording bounded, ephemeral in-memory events with automatic UUID/MAC/secret redaction.
     - Documented future narrowly scoped privileged helper architecture in `docs/architecture.md` without implementing or activating any privileged service.
  4. **Strict Tool Registry & Deterministic Dispatcher:**
     - Implemented immutable `TOOL_REGISTRY` (`src/hardwaregpt/tools/registry.py`) covering 9 tools with strict `extra="forbid"`, `strict=True` Pydantic input schemas and availability checks.
     - Implemented `ToolDispatcher` (`src/hardwaregpt/tools/dispatcher.py`) with static `MappingProxyType` handler dispatch, payload byte/depth limits, policy-override rejection, and sanitized error responses.
     - Added `--list-tools` CLI flag (`cli.py`) and comprehensive Phase 3 security/dispatcher tests (`tests/test_security_phase3.py`, `tests/test_tools_dispatcher.py`).
  5. **Security Acceptance Review & Hardening:**
     - Enforced tool-level `timeout_seconds` budgets inside `ToolDispatcher` (`_DeadlineRunner`).
     - Shared global concurrency semaphores across `CommandRunner` and `ToolDispatcher` instances.
     - Strengthened `ApprovedPathReader` with component-wise `dir_fd` + `O_NOFOLLOW` traversal and documented remaining parent-directory TOCTOU and detached-descendant `killpg` limitations.
     - Routed `cli.py` through `PrivilegePolicy` and `ToolDispatcher` so CLI entrypoints cannot bypass least-privilege checks.
     - Added `docs/security.md`, `docs/threat_model.md`, and acceptance regression tests (`tests/test_security_acceptance_phase3.py`).

## Phase 4 — Hardware Data Normalization and AI-Ready Evidence Layer
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`), Python 3.14.4 (`.venv`)
- **Completed Tasks:**
  1. **Standardized Unit Conversions (`normalization/units.py`):** Exact `Decimal` binary (`1024^k`) vs decimal (`1000^k`) byte conversions, `Hz`/`MHz`/`GHz`, explicit `MT/s` transfer rates, NVIDIA MiB-to-bytes handling, strict `NaN`/`Inf`/`bool`/bounds rejection, and non-clamping utilization consistency checks.
  2. **Evidence & Provenance (`normalization/evidence.py`, `normalizer.py`):** Immutable `EvidenceFact` DAG with unique `fact_id`s, verified `derived_from` targets, cycle detection, UTC timestamp validation, equivalent-scope conflict detection, untrusted hardware string sanitization (ANSI/control/bidi stripping), and selective `not_inspected` modeling.
  3. **Capabilities, Summary & AI Envelope (`capabilities.py`, `summary.py`, `envelope.py`):** 10-capability assessment synchronized to valid `evidence`, deterministic non-LLM summary generator, and versioned `AIReadyResponseEnvelope` (`1.0.0`) enforcing a `65,536`-byte UTF-8 JSON budget via structural compaction.
  4. **Dispatcher & CLI Integration (`tools/dispatcher.py`, `cli.py`):** Added `ToolDispatcher.dispatch_normalized` / `dispatch_normalized_json` and `--view {standard,summary,evidence,capabilities,ai-envelope}` while preserving backward compatibility and Phase 3 security controls.
  5. **Documentation:** Added `docs/data_schema.md` and `docs/evidence_model.md` and updated `README.md`, `docs/architecture.md`, `docs/security.md`, `docs/threat_model.md`, and `docs/progress.md`.

## Phase 5 — Ollama and Local LLM Integration
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`), Ollama `0.40.22` (user-local in `/home/dell/.local/ollama`, `OLLAMA_MODELS=/mnt/d/.ollama_models`), `qwen2.5:3b` (`Q4_K_M`, `1.93 GB`)
- **Completed Tasks:**
  1. **Environment & Safe User-Local Install:** Verified `C:\` vs `D:\` host space (`C:\` ~4.13 GiB free vs `D:\` ~160 GiB free); downloaded and SHA-256 verified `ollama-linux-amd64.tar.zst` (`v0.40.22`), inspected 80 archive members, extracted user-locally via Python 3.14 `compression.zstd` without `sudo` or systemd, and pulled only `qwen2.5:3b` onto `D:\`.
  2. **Cross-Unit Evidence Fix (`normalization/evidence.py`):** Normalized binary/decimal bytes and frequency dimensions (`1 GiB == 1024 MiB`, `1 GB == 1000 MB`, rounding-aware derived tolerance, `MHz` vs `MT/s` kept strictly separate).
  3. **Local LLM Package (`src/hardwaregpt/llm/`):** Implemented `LLMConfig` (literal `127.0.0.1:11434`, `num_ctx=4096`, `temperature=0.1`, `num_predict=512`, `keep_alive="0s"`), strict Pydantic models (`models.py`), stdlib `http.client` `OllamaClient` (no proxies/redirects, wall-clock deadlines, `read1` streaming TTFT, bounded responses, strict duplicate-key/`NaN` rejection, `1` concurrent inference), `prompts.py`, `context_budget.py`, and `benchmark.py`.
  4. **CLI & Testing:** Added `--llm-status`, `--llm-models`, `--llm-info`, `--llm-test`, `--llm-benchmark`, and `--model` to `cli.py`, plus mocked unit tests and opt-in `tests/test_ollama_live.py`.
  5. **Live Benchmarking & Docs:** Verified live `qwen2.5:3b` CPU inference (`10.35 tok/s` avg, `100%` JSON validity, `4/4` non-executing tool-calling probe pass) and documented setup, model selection, integration, and results.

## Phase 6 — AI Function Calling and Evidence-Grounded Hardware Answers
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`, migrated to `D:\WSL\Ubuntu`), Python 3.14.4, Ollama `0.40.22`, `qwen2.5:3b` (`Q4_K_M`, CPU-only, `OLLAMA_NO_CLOUD=1`)
- **Completed Tasks:**
  1. **Complete Evidence Coverage (`normalization/normalizer.py`):** Expanded `EvidenceFact` emission and `derived_from` lineage across all 8 inspected categories (`environment`, `cpu`, `memory`, `memory_hardware`, `storage`, `gpu`, `motherboard`, `bios`) with dedicated coverage tests (`tests/test_evidence_coverage.py`).
  2. **Deadline & Multi-Turn Budget Extensions (`llm/client.py`, `llm/models.py`, `llm/context_budget.py`, `tools/dispatcher.py`):** Added remaining-budget `timeout_seconds`, `unload_model()` cleanup, multi-turn `tool_calls`/`tool_name` support, `verify_chat_request_budget()` accounting for native tool schemas and turn messages, and `timeout_budget_seconds` propagation into `ToolDispatcher`.
  3. **Bounded Orchestration & Grounded Answers (`src/hardwaregpt/ai/`):** Implemented `OrchestrationConfig`, `AskResponseEnvelope`, dynamic native tool schema generation, pre-execution `validate_tool_call_batch()`, 120s shared monotonic deadline orchestration (`max_tool_proposals=8`, `max_tool_executions=4`, `max_orchestration_rounds=3`, bounded `keep_alive="60s"` with error unloading), and deterministic Python fact/scope rendering with safe fallbacks.
  4. **CLI Integration & Testing:** Added `hardwaregpt --ask "..."` and `--ask "..." --json`, regression/adversarial suites (`tests/test_ai_tool_schemas.py`, `tests/test_ai_grounding.py`, `tests/test_ai_orchestrator_mocked.py`, `tests/test_ai_cli_mocked.py`), and opt-in `tests/test_ai_evaluation_live.py`.
  5. **Live Benchmark & 22-Question Evaluation:** Verified `keep_alive="60s"` warm speedup (`38.21 s` vs `113.73 s`), `100%` native tool selection (`18/18`), `66.67%` native structured plan JSON rate (`12/18`), `33.33%` safe deterministic fallback (`6/18`), `100%` final system accuracy (`22/22`), `100%` WSL scope & evidence integrity, `0` unauthorized executions, and `0` leaks; documented in `docs/function_calling.md`, `docs/grounded_answers.md`, and `docs/ai_evaluation.md`.
  6. **Phase 6 Acceptance Review Hardening:** Excluded hostnames and Windows mount paths from LLM tool payloads & audit logs, strengthened structural rejection of unsupported non-numeric device claims in `general_explanation` / `summary_note`, reconciled `240.0s` max deadline cap (`120.0s` default), prevented unloading deadline overruns or cross-request interference, and added `tests/test_phase6_acceptance_audit.py`.

## Phase 7 — Conversation Memory and Multi-Turn AI Interaction
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`, `D:\WSL\Ubuntu`), Python `3.14.4`, Ollama `0.40.22`, `qwen2.5:3b` (`Q4_K_M`, CPU-only)
- **Completed Tasks:**
  1. **Ephemeral Session & Concurrency Manager (`src/hardwaregpt/conversation/session.py`, `config.py`, `models.py`):** Implemented strictly in-memory bounded sessions (`<= 16` active sessions, `<= 8` turns/session, `<= 32 KiB`/session, `<= 512 KiB` global, `1800s` TTL, per-session `RLock` + `session_epoch` invalidation on reset/close/timeout/cancellation).
  2. **Deterministic Reference Resolver & Topic Tracking (`topics.py`, `resolver.py`):** Supported 11 topic categories, GPU VRAM vs system RAM, CPU vs GPU cores, storage capacity vs free space, explicit topic switches, dedicated `clarification_required` status (`PendingClarification`), and refusal immunity against persistent prompt-injection / forged-fact claims.
  3. **Fact-Level Freshness & Context Budgeting (`freshness.py`, `context.py`):** Implemented fresh-first inspection, turn-qualified `t{n}.*` historical provenance with unchanged UTC timestamps and explicit `[HISTORICAL OBSERVATION]` labeling, and `<= 256`-token Round-1 conversation context with oldest-first eviction.
  4. **Orchestrator & Interactive CLI (`ai/orchestrator.py`, `ai/grounding.py`, `cli.py`):** Integrated validated follow-up intent hints cleanly, fixed `\b...\b` word-boundary topic detection, and added interactive `hardwaregpt --chat` (`/help`, `/reset`, `/context`, `/exit`, EOF/Ctrl+C/offline resilience) while preserving stateless `--ask`.
  5. **Testing, Multi-Turn Evaluation & Docs:** Added `23` mocked tests + `1` live opt-in test (`240 passed, 3 skipped`), verified `100%` mocked evaluation (`16` scenarios / `49` turns) and full live `qwen2.5:3b` opt-in test (`HARDWAREGPT_LIVE_OLLAMA=1 tests/test_conversation_evaluation_live.py`: `1 passed in 1173.62s`, `13` scenarios / `40` turns, `100%` freshness compliance, `0` violations), and added `docs/conversation_memory.md`, `docs/context_management.md`, and `docs/conversation_evaluation.md`.

## Phase 8 — Professional User Interface and Hardware Dashboard
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`, `D:\WSL\Ubuntu`), Python 3.14.4, `.venv`, Ollama `0.40.22`, `qwen2.5:3b` (`Q4_K_M`, CPU-only)
- **Completed Tasks:**
  1. **Optional UI Dependency Installation (`pyproject.toml`, `requirements-ui.lock`):** Added `hardwaregpt[ui]` (`streamlit==1.68.0`) and `hardwaregpt-ui` entrypoint cleanly into `.venv` (`33` newly added packages, `44` total, `python -m pip check` clean, `.venv` `39M -> 512M` / `+473 MiB`).
  2. **Loopback Launcher & Streamlit Configuration (`.streamlit/config.toml`, `src/hardwaregpt/ui/launcher.py`, `cli.py`):** Configured dark-first theme, stripped conflicting `STREAMLIT_*` env vars, enforced `127.0.0.1:8501` (`enableCORS=true`, `enableXsrfProtection=true`, `gatherUsageStats=false`), handled missing Streamlit and occupied ports cleanly, and added `hardwaregpt --ui` working from `/tmp` and repo root.
  3. **Thin Service Adapter, Session Caching & Security (`services.py`, `session_state.py`, `theme.py`, `config.py`, `evidence.py`):** Reused `ToolDispatcher` and `ConversationManager` without duplication, redacted hostnames & Windows `/mnt/` paths for UI retention, enforced per-browser-session `<= 8` turns / `<= 32 KiB` chat / `<= 128 KiB` combined state limits, added `60s` dynamic telemetry staleness + historical failure retention, duplicate/epoch request guards, and plain-text XSS/SVG/Markdown neutralization.
  4. **10-Page Responsive Interface (`app.py`, `navigation.py`, `chat.py`, `dashboard.py`, `components.py`, `diagnostics.py`):** Implemented all 10 pages with zero auto-execution on navigation, explicit manual inspect triggers, and strict GPU/WSL scope labeling (never reporting `0 physical GPUs` when unverified).
  5. **Automated & Live Verification + Docs:** Added `17` default Phase 8 tests (`tests/test_ui_config_and_services.py`, `tests/test_ui_session_and_security.py`, `tests/test_ui_apptest_mocked.py`, `tests/test_ui_live.py` WSL2 check -> `257 passed, 4 skipped in 21.31s`), verified live `HARDWAREGPT_LIVE_OLLAMA=1` multi-turn `AppTest` (`2 passed in 181.05s`, latencies `102.49s`/`30.03s`/`46.61s`), verified live `127.0.0.1:8501` HTTP endpoints & RSS (`63,984 KiB`), completed live Chrome DevTools QA (`bcd8ac1`), and added `docs/ui_architecture.md`, `docs/ui_user_guide.md`, and `docs/ui_testing.md`.

## Phase 9 — Performance Optimization, Structured Answer Presentation, UI/UX Polish & Final Evaluation
- **Target Environment:** WSL2 Ubuntu (`/home/dell/HardwareGPT`, `D:\WSL\Ubuntu`), Python 3.14.4, `.venv`, Ollama `0.40.22`, `qwen2.5:3b` (`Q4_K_M`, CPU-only)
- **Completed Tasks:**
  1. **Baseline & Frozen Evaluation Set (`ae61642`):** Captured controlled 8-case Phase 8 baseline on `bcd8ac1` (`43.51 s` median, `16` LLM rounds, `2` context fallbacks) and froze `tests/data/phase9_eval_dataset.json` (`108` cases: `80` `dev` + `28` untouched `held_out`).
  2. **Stage 9A — Hybrid Deterministic Router & Context Compaction (`c10d82d`):** Implemented `src/hardwaregpt/ai/router.py`, confidence-aware fast-path execution inside `ai/orchestrator.py` (working offline with `0` LLM calls), negation tool filtering, zero-schema `llm_general`, and compact tool-result payloads, wired into `ConversationManager` and `cli.py` (`--hybrid`).
  3. **Stage 9B — Structured Answer Presentation (`bdfe801`):** Fixed newline flattening without altering Phase 4's `sanitize_hardware_string()` via `sanitize_multiline_hardware_string()` & `sanitize_ui_text(..., preserve_newlines=True)`, and added schema-versioned `StructuredAnswerPresentation` (`SpecCardItem`, plain-English scope labels, evidence-traceable cards, focused answers, and UTF-8 budget guards).
  4. **Stage 9C — Professional UI/UX Refinement (`7f68a36`):** Added original microchip SVG logo & data-URI favicon (`ui/assets.py`), distinct sidebar page icons, sidebar conversation controls & manual Ollama health/model status, welcome hero + 6 untruncated suggested cards, two-step immediate transition (`KEY_PENDING_PROMPT`) with right-aligned user bubbles & structured assistant cards, Deploy-button hiding, and honest runtime footer.
  5. **Stage 9D — Independent Evaluation, Live Benchmarks & Chrome QA:** Verified `273 passed, 5 skipped` default tests, `100.0%` (`80/80`) `dev` / `89.29%` (`25/28`) untouched `held_out` / `97.22%` (`105/108`) combined mocked evaluation (`0` leaks, `0` prohibited tool calls), controlled Phase 9 speedup (`43.51 s -> 20.91 ms` median, `16 -> 1` LLM rounds, `90%` general prompt token reduction), `37`-case live WSL2+Ollama evaluation (`94.59%`, deterministic P95 `165.87 ms`), complete live Chrome DevTools QA across viewports & `CPUs` plural routing fix, and Phase 9 documentation (`docs/hybrid_routing.md`, `docs/evaluation_phase9.md`, `docs/benchmarks_phase9.md`).
  6. **Phase 9 Final Acceptance Audit:** Fixed generalizable anaphoric follow-up detection (`ho_fu_01`), RAM stick/module upgrade routing (`ho_upg_01`), multi-component presentation (`ho_wsl_01` retaining semantic `status="partial"`), unsafe credential/UUID verbs, and dual `[theme.dark]`/`[theme.light]` runtime switching (`--theme auto`); isolated cold vs. warm complex query profiling (`93.31s` cold CPU load / `112.70s` browser vs. `32.13s` warm); froze & evaluated untouched `32`-case `tests/data/phase9_heldout_v2.json` (`96.88%`, `31/32`, `0` violations/leaks); verified `278 passed, 5 skipped` regression suite + `37/37` live post-fix evaluation + dual-theme live Chrome QA.
