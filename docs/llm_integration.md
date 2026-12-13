# Local LLM Integration Architecture (Phase 5)

## 1. HTTP Client Design (`src/hardwaregpt/llm/client.py`)

HardwareGPT uses Python's standard library **`http.client.HTTPConnection`** directly:
- **Zero New Dependencies:** Requires no external HTTP package in `.venv`.
- **Proxy Immunity & Redirect Rejection:** Does not consult `HTTP_PROXY` / `HTTPS_PROXY` environment variables and explicitly rejects all HTTP `3xx` redirects (`OllamaSecurityError`).
- **Literal Loopback & Fixed Routes:** Restricted by `LLMConfig` (`src/hardwaregpt/llm/config.py`) to `http://127.0.0.1:11434` (no DNS `localhost`, no remote hosts, no credentials, no query strings) and fixed routes: `/api/version`, `/api/tags`, `/api/show`, `/api/generate`, `/api/chat`.
- **Deadlines & Bounded Streaming:** Enforces `connect_timeout_s` (`5.0s`) and a total wall-clock `generation_timeout_s` (`120.0s`) across every socket read (defeating slow-trickle responses), plus chunked response capping (`max_response_bytes = 131_072`) before JSON parsing.
- **Strict JSON Validation:** Rejects malformed UTF-8/JSON, duplicate keys, and `NaN`/`Infinity` constants (`parse_strict_json_bytes`).
- **Concurrency & Retries:** Process-wide `_GLOBAL_INFERENCE_SEMAPHORE` (`1` concurrent inference), zero automatic retries, no automatic model pull/delete, and no cloud fallback.
- **Client Timeout Limitation:** Closing the client socket after `OllamaTimeoutError` stops client waiting, **but Ollama may continue server-side CPU inference briefly until generation finishes or the server detects connection close**, so keep `max_concurrent_requests=1` and conservative `num_predict`.

## 2. Configuration & Memory Retention (`src/hardwaregpt/llm/config.py`)

Benchmark defaults (`LLMConfig`):
- `model="qwen2.5:3b"`, `endpoint="http://127.0.0.1:11434"`, `temperature=0.1`, `num_ctx=4096`, `num_predict=512`, `seed=42`, `connect_timeout_s=5.0`, `generation_timeout_s=120.0`, `max_request_bytes=32768`, `max_response_bytes=131072`, `max_concurrent_requests=1`, `keep_alive="0s"`.
- **`keep_alive` Behavior:** Diagnostic CLI commands (`--llm-test`) default to `keep_alive="0s"` (Ollama unloads the model immediately after inference to free RAM in the 7.59 GiB WSL2 VM); multi-prompt benchmarks temporarily use `keep_alive="2m"` between warm cases and `0` on the final request.

## 3. Prompt Management & Context Budgeting (`prompts.py`, `context_budget.py`)

- **Role Separation:** `build_hardware_chat_messages()` keeps trusted `HARDWAREGPT_SYSTEM_PROMPT` in the `system` role and wraps hardware evidence inside explicit `[BEGIN_UNTRUSTED_HARDWARE_EVIDENCE]` markers in the `user` role. System prompts alone do not prevent semantic prompt injection.
- **Conservative Token Budgeting:** `ConservativeTokenEstimator` estimates dense JSON punctuation, numeric runs, code symbols, and multi-byte UTF-8 sequences with a `1.15x` safety margin plus template framing (`MESSAGE_TEMPLATE_OVERHEAD_TOKENS=16`, `CHAT_FRAMING_OVERHEAD_TOKENS=32`) — never relying on naive `chars / 3.5` heuristics or silent Ollama truncation.
- **Evidence Selection:** Never sends raw 49 KB snapshots; preserves `fact_id`, `scope`, `unit`, transitive `derived_from` dependencies, and essential `limitations`, failing safely (`ContextBudgetError`) when budgets cannot be established.

## 4. Structured Responses & CLI (`models.py`, `cli.py`)

- Models: `LLMMessage`, `ToolCallProposal`, `LLMRequest`, `LLMResponse`, `ModelInformation`, `InferenceMetrics`, `LLMError` (`extra="forbid"`, `frozen=True`).
- All model outputs carry `DEFAULT_UNTRUSTED_MODEL_NOTICE`; valid JSON does not prove factual correctness, and **zero model-proposed tool calls are executed in Phase 5**.
- CLI flags: `--llm-status`, `--llm-models`, `--llm-info`, `--llm-test`, `--llm-benchmark`, and `--model` (compatible with `--json`; hardware inspection commands continue working when Ollama is offline).
