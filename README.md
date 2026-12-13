# HardwareGPT — AI-Powered Linux Hardware Assistant

HardwareGPT is a modular, security-first Python assistant for inspecting Linux hardware safely and deterministically.

- **Phase 1**: Read-only telemetry foundation, allow-listed `CommandRunner`, Pydantic v2 models, and WSL2 boundary modeling.
- **Phase 2**: Editable installation, `ApprovedPathReader`, single-pass sanitized `lshw`, GPU detection, advanced RAM slot inspection, motherboard & BIOS inspection, and privacy filtering.
- **Phase 3**: Untrusted-input security boundary (`TOOL_REGISTRY`, `ToolDispatcher`), streaming subprocess bounds, `dir_fd` + `O_NOFOLLOW` sysfs reads, `PrivilegePolicy`, and ephemeral `SecurityAuditLogger`.
- **Phase 4**: Deterministic hardware data normalization, binary/decimal/frequency/MT/s unit conversion, `EvidenceFact` provenance DAG, 10-capability assessment, deterministic non-LLM summaries, and a UTF-8 size-bounded `AIReadyResponseEnvelope` (`schema_version="1.0.0"`).
- **Phase 5**: User-local Ollama integration (`http://127.0.0.1:11434`, `qwen2.5:3b` CPU inference), stdlib `http.client` security wrapper, conservative context budgeting, cross-unit conflict comparison, non-executing tool-calling probe, and LLM diagnostic CLI commands.
- **Phase 6**: Bounded AI function calling (`TOOL_REGISTRY` native schemas, pre-execution batch validation), evidence-grounded Python rendering (`hardwaregpt --ask` and `--ask --json`), monotonic 120s deadline enforcement, bounded `keep_alive="60s"` with error unloading, complete 8-category evidence coverage, and 22-question live evaluation.
- **Phase 7**: Session-only ephemeral conversation memory (`src/hardwaregpt/conversation/`), deterministic follow-up & ambiguity resolution (`clarification_required`), fact-level freshness & turn-qualified historical provenance (`t{n}.*`), `<= 256`-token compact conversation context, and interactive `hardwaregpt --chat` (`/help`, `/reset`, `/context`, `/exit`).
- **Phase 8**: Local Streamlit Web UI (`src/hardwaregpt/ui/`, `127.0.0.1:8501`, optional `hardwaregpt[ui]` with `streamlit==1.68.0`), 10-page hardware & AI dashboard, per-browser-session `128 KiB` caching (`60s` dynamic stale policy), plain-text XSS/Markdown neutralization, and loopback launcher (`hardwaregpt --ui` / `hardwaregpt-ui`).
- **Phase 9**: Hybrid deterministic intent routing (`src/hardwaregpt/ai/router.py`), offline-capable fast hardware answers (`43.51 s -> 20.91 ms` median latency on controlled 8-case comparison, `93.75%` fewer LLM calls), readable `StructuredAnswerPresentation` (`ai/presentation.py`, newline-preserving UI sanitization, `SpecCardItem` cards, human-friendly scope labels), microchip SVG branding, ChatGPT-style welcome-to-conversation transition, and 108-case + live evaluation (`docs/evaluation_phase9.md`, `docs/benchmarks_phase9.md`).

## Quick Start (WSL2 Ubuntu)

```bash
# Existing Phase 1-4 hardware inspection commands (work offline without Ollama)
.venv/bin/hardwaregpt
.venv/bin/python -m hardwaregpt --json
.venv/bin/hardwaregpt --section gpu
.venv/bin/hardwaregpt --list-tools
.venv/bin/hardwaregpt --view summary
.venv/bin/hardwaregpt --view capabilities
.venv/bin/hardwaregpt --view evidence
.venv/bin/hardwaregpt --view ai-envelope

# Phase 5 local Ollama diagnostic & benchmark commands
.venv/bin/hardwaregpt --llm-status
.venv/bin/hardwaregpt --llm-models
.venv/bin/hardwaregpt --llm-info --model qwen2.5:3b
.venv/bin/hardwaregpt --llm-test
.venv/bin/hardwaregpt --llm-benchmark

# Phase 6-9 single-turn Q&A (legacy AI pipeline vs Phase 9 hybrid fast-path)
.venv/bin/hardwaregpt --ask "What processor do I have?"
.venv/bin/hardwaregpt --ask "What processor do I have?" --hybrid
.venv/bin/hardwaregpt --ask "Can I upgrade my RAM to 32 GB?" --hybrid --json

# Phase 7-9 interactive session-only multi-turn chat
.venv/bin/hardwaregpt --chat --hybrid

# Phase 8-9 local browser web interface (requires optional hardwaregpt[ui] -> streamlit==1.68.0; hybrid mode enabled)
.venv/bin/hardwaregpt --ui
# or directly:
.venv/bin/hardwaregpt-ui

# Run default automated test suite (mocked HTTP & AppTest; Ollama not required)
.venv/bin/pytest

# Run opt-in live Ollama & Phase 9 benchmark/evaluation tests (requires local Ollama + qwen2.5:3b)
HARDWAREGPT_LIVE_OLLAMA=1 .venv/bin/pytest tests/test_ollama_live.py tests/test_ai_evaluation_live.py tests/test_conversation_evaluation_live.py tests/test_ui_live.py tests/test_phase9d_evaluation_live.py
```

Note: `--ui`, `--chat`, `--ask`, `--list-tools`, and `--llm-*` commands cannot be combined with `--view` or `--section` (other than defaults); `--hybrid` applies only to `--ask` and `--chat`.

## Documentation

- [Architecture](docs/architecture.md)
- [Data Schema & Units](docs/data_schema.md)
- [Evidence & Provenance Model](docs/evidence_model.md)
- [Ollama Setup](docs/ollama_setup.md)
- [Model Selection](docs/model_selection.md)
- [LLM Integration](docs/llm_integration.md)
- [Benchmark Results](docs/benchmark_results.md)
- [AI Function Calling](docs/function_calling.md)
- [Grounded Answers](docs/grounded_answers.md)
- [AI Evaluation Report](docs/ai_evaluation.md)
- [Conversation Memory Architecture](docs/conversation_memory.md)
- [Conversation Context Management](docs/context_management.md)
- [Multi-Turn Conversation Evaluation](docs/conversation_evaluation.md)
- [Hybrid Routing Architecture](docs/hybrid_routing.md)
- [Phase 9 Evaluation Report](docs/evaluation_phase9.md)
- [Phase 9 Benchmark Comparison](docs/benchmarks_phase9.md)
- [Web UI Architecture](docs/ui_architecture.md)
- [Web UI User Guide](docs/ui_user_guide.md)
- [Web UI Verification & Testing](docs/ui_testing.md)
- [Security Controls](docs/security.md)
- [Threat Model](docs/threat_model.md)
- [Progress Log](docs/progress.md)
