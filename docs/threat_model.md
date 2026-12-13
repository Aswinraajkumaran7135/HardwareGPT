# HardwareGPT Threat Model (Phases 1–3)

## 1. System Scope & Trust Boundaries

HardwareGPT runs as an unprivileged local Linux process (currently in Ubuntu WSL2) to collect read-only hardware telemetry. Phase 3 establishes the security boundary ahead of future local LLM integration:

- **Untrusted Zone:** Future LLM-generated tool calls, raw JSON payloads (`ToolDispatcher.dispatch_json`), CLI inputs, and malformed/adversarial hardware command outputs.
- **Trusted Security Boundary:** `ToolDispatcher`, `TOOL_REGISTRY`, `PrivilegePolicy`, `CommandRunner`, `ApprovedPathReader`, and `SecurityAuditLogger`.
- **Kernel / OS Boundary:** Linux `/usr/bin/*`, explicitly approved optional utilities, `/sys/class/dmi/id/*`, and `/dev/dxg`.

## 2. Protected Assets

1. **Host Integrity:** Preventing arbitrary command execution, shell injection, privilege escalation, or filesystem tampering.
2. **Confidentiality / Privacy:** Protecting system/board serial numbers, hardware UUIDs, MAC addresses, asset tags, user files, SSH keys, credentials, and environment secrets.
3. **Availability:** Preventing memory exhaustion, hung subprocesses, or unbounded concurrent subprocess spawning.
4. **Telemetry Accuracy:** Preventing virtual/paravirtualized WSL2 devices from being misrepresented as physical bare-metal hardware.

## 3. Threat Vectors & Mitigations

| Threat | Mitigation Implemented | Residual Risk / Notes |
| --- | --- | --- |
| **Untrusted AI tool call requesting arbitrary binary or shell command** | Static `TOOL_REGISTRY` + immutable `_STATIC_HANDLERS`; `extra="forbid"` & `strict=True` input schemas; `CommandRunner` fixed `CommandSpec` args & `shell=False` | Zero dynamic `eval`/`exec`/`importlib` paths |
| **Policy override via tool arguments (`sudo`, `timeout`, `persist_path`)** | `_POLICY_OVERRIDE_KEYS` rejection + strict Pydantic schemas reject unknown keys and enforce `tool_def.timeout_seconds` via `_DeadlineRunner` | Policy objects are configured only in trusted host code |
| **Subprocess memory exhaustion / runaway output** | Streaming `Popen` + `selectors` chunked reads abort immediately when stdout or stderr exceeds `max_output_bytes` | None within single process group |
| **Hung child or grandchild processes** | `start_new_session=True` + wall-clock deadline + `os.killpg(..., SIGKILL)` | Descendants that deliberately call `setsid()`/`setpgid()` escape process-group kill without cgroups/PID namespaces |
| **Concurrent request flooding** | Shared `_GLOBAL_DISPATCH_SEMAPHORE` and `_GLOBAL_COMMAND_SEMAPHORE` with bounded acquire timeout | Per-process only (cross-process limits require OS/cgroup controls) |
| **Path traversal & symlink escape on sysfs reads** | Fixed `path_id` registry, `realpath` root & filename checks, `dir_fd` + `O_NOFOLLOW` walk, `fstat(S_ISREG)` check | Mutable user-writable directories remain subject to directory rename races; production `sysfs` is root-owned |
| **Privilege escalation / running as root** | `PrivilegePolicy` rejects `geteuid() == 0` in both `ToolDispatcher` and `cli.py`; no `sudo`, setuid, or privileged helper in Phase 3 | Future privileged telemetry requires a separate RPC-scoped helper (documented in `docs/architecture.md`) |
| **Sensitive identifier leakage in outputs, errors, or logs** | Narrowly scoped queries (`lshw -C ...`, non-identifying `nvidia-smi`), transient parsing, static validation error messages, `may_contain_sensitive_output`, and `SecurityAuditLogger` regex scrubbing | Custom external tools added in future phases must be reviewed individually |
| **Malicious hardware strings / terminal or prompt injection** | `sanitize_hardware_string()` strips ANSI CSI/OSC, C0/C1 controls, and Unicode bidi controls; `AIReadyResponseEnvelope` includes explicit `data_trust_notice` | String sanitization cannot neutralize semantic prompt injection; future LLM layer must isolate untrusted data from instructions |
| **Oversized AI tool responses** | `build_ai_ready_envelope()` enforces a `65,536`-byte UTF-8 JSON limit via structural compaction while preserving schema and evidence DAG integrity | Extreme tight budgets degrade cleanly to a small structured `ResponseSizeExceeded` error envelope |
| **Remote LLM exfiltration / SSRF / proxy hijacking** | `OllamaClient` uses stdlib `http.client` pinned to `127.0.0.1:11434`, ignores proxy env vars, rejects 3xx redirects, and server runs with `OLLAMA_NO_CLOUD=1` | Localhost binding does not authenticate other local processes on the same host |
| **Slow trickle HTTP / oversized Ollama responses** | Wall-clock deadline enforced across connect + every read chunk; streaming byte cap aborts reads exceeding `max_response_bytes` | Server-side CPU inference may continue briefly after client socket close until completion |
| **Untrusted model tool calls or malformed JSON** | `parse_strict_json_bytes()` rejects duplicate keys and `NaN`/`Infinity`; `validate_tool_call_batch()` enforces `TOOL_REGISTRY`, proposal/execution caps, and `ToolDispatcher` policy before any execution | Model compliance is never trusted for authorization |
| **LLM hallucinated device claims / wrong hardware scope / dangling evidence** | Python verifies `cited_fact_ids` exist and match question topics, expands `derived_from` provenance, structurally suppresses `general_explanation`/`summary_note` on device responses (and rejects non-numeric/numeric device claims on general prose), and renders hardware deterministically | Evaluated against 22 live prompts + adversarial mocked suite; not a formal mathematical proof across arbitrary inputs |
| **Infinite or slow multi-round tool loops / concurrent unload interference** | Monotonic 120s default (240s max) deadline, `max_orchestration_rounds=3`, `max_tool_executions=4`, deduplication, and non-blocking active-request-aware `unload_model()` skipped when `<= 0.25s` remains | Client disconnect does not instantly abort server-side CPU token generation; skipped unload expires via `60s` keep-alive TTL |
| **Persistent prompt injection / false user facts across chat turns** | Independent `inspect_question_intent()` before resolution & inside `orchestrator.ask()`; refused/failed turns never commit to session state; user claims never enter `HistoricalObservationRecord` | Semantic prompt tricks are bounded by immutable `TOOL_REGISTRY`, dispatcher schemas, and Python fact rendering |
| **Concurrent turn races, reset/close resurrection, or unbounded session RAM** | Per-session `RLock` reservation + atomic `session_epoch` check before commit; active session cap (`16`), turn cap (`8`), per-session (`32 KiB`) & global (`512 KiB`) FIFO eviction | Serialized byte caps do not equal exact Python heap size; `/reset` drops app references without forensically wiping OS/Ollama RAM |
| **Stale telemetry substitution or cross-turn fact ID collision** | Fresh-first live inspection per current question; explicit `[HISTORICAL OBSERVATION]` labeling with unchanged UTC timestamp; `t{n}.` qualified provenance IDs | Dynamic metrics reflect kernel/WSL VM values at query time and may change between turns |
| **Web UI network exposure / `STREAMLIT_*` env override / XSRF** | Launcher strips `STREAMLIT_*` overrides, pins `127.0.0.1:8501`, enforces CORS + XSRF + telemetry off, and validates `UIConfig` against non-loopback addresses | Loopback binding does not authenticate separate local user processes on the same machine |
| **Stored/reflected XSS or external image tracking via hardware/chat text** | `sanitize_ui_text()` strips HTML/SVG/scripts and Markdown images/links; UI renders untrusted prose inside `st.text`; `STATIC_UI_CSS` has zero remote assets | Users copying text externally should still treat raw hardware strings as untrusted |
| **Cross-tab session/cache leak or browser tab refresh flooding** | Per-tab `st.session_state` handles & isolated `128 KiB` cache; page nav triggers zero auto-runs; `_SessionRequestGuard` deduplicates tokens & checks `session_epoch` | Serialized byte cap approximates retained JSON payload rather than exact Python process RSS |
| **Bypassing security/negation via deterministic fast-path keywords** | `inspect_question_intent()` runs first; deterministic dispatch uses `ToolDispatcher`; negated tools placed in `prohibited_tools` and enforced even against `llm_complex` tool proposals | Pattern-based routing conservatively falls back to `llm_complex`/`clarification` when intent nuance is uncertain |
| **Pending rerun double-submit or stale post-reset replay in Chat UI** | Two-phase `KEY_PENDING_PROMPT` + unique `KEY_PENDING_TOKEN` + `KEY_IN_FLIGHT` disables chat input while active & verifies `session_epoch` before rendering | Closing/reloading browser cannot instantly halt active CPU token generation inside Ollama |
