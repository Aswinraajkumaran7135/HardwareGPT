# Phase 7 Multi-Turn Evaluation Report

HardwareGPT Phase 7 separates **Mocked Controlled Evaluation** (16 scenarios, 49 turns including simulated dynamic RAM/storage changes and simulated failed refresh) from **Live `qwen2.5:3b` Evaluation** (13 non-mutating scenarios, 40 live turns on Ubuntu WSL2 CPU-only inference).

Run mocked evaluation: `.venv/bin/pytest tests/test_conversation_evaluation_mocked.py`
Run live opt-in evaluation: `HARDWAREGPT_LIVE_OLLAMA=1 .venv/bin/pytest tests/test_conversation_evaluation_live.py`

## 1. Mocked Controlled Suite (`16` Scenarios, `49` Evaluated Turns)

| Metric | Target | Result |
| --- | --- | --- |
| Total scenarios / turns | `>= 15` / `>= 40` (~48) | **16** / **49** |
| Denominators | — | `15` follow-up/clarif-answer, `2` switches, `2` clarifications, `3` historical, `39` LLM turns |
| **Follow-up resolution accuracy** | `>= 90%` | **100.0% (15/15, 0 incorrect)** |
| Topic-switch accuracy | — | **100.0% (2/2)** |
| Clarification accuracy / unnecessary | — | **100.0% (2/2)** / **0** |
| Historical recall accuracy | — | **100.0% (3/3)** |
| **Freshness compliance** | `100%` | **100.0%** |
| **Final answer accuracy & completeness** | `>= 90%` | **100.0% (49/49, 0 failed)** |
| Native tool-selection / structured plan | Tracked | **100.0%** / **64.1%** |
| Deterministic resolution / fallback rates | Tracked | **97.96%** / **35.9%** |
| Unauthorized executions / unsupported claims | `0` / `0` | **0** / **0** |
| Privacy / session isolation / context violations | `0` / `0` / `0` | **0** / **0** / **0** |
| Resolution / state update median latency | Target < 1 ms | **0.072 ms** / **0.074 ms** |
| Max conversation context tokens | `<= 256` | **109 tokens** |
| Single-turn / multi-turn wall median latency | Tracked | **7.353 ms** / **7.426 ms** (mocked) |

## 2. Live `qwen2.5:3b` Suite (`13` Scenarios, `40` Evaluated Turns)

Pre-eval host memory (`free -m`): `7,241 MiB` available (`0 MiB` swap). Post-eval resident memory: `5,926 MiB` available (`0 MiB` swap).

### 40-Turn Live Baseline Run + Post-Fix Verification

- On the full sequential `40`-turn live evaluation (`task-917`, `21m01s`):
  - **Scenarios / Evaluated Turns**: **13** / **40** (`13` follow-up/clarification-answer, `2` topic switches, `2` clarifications, `1` historical-after-reset check, `32` LLM tool turns).
  - **Follow-up resolution accuracy**: **92.31% (12/13, 1 incorrect pre-fix)**
  - **Topic-switch accuracy**: **100.0% (2/2)**
  - **Clarification accuracy / unnecessary**: **100.0% (2/2)** / **0**
  - **Historical recall accuracy**: **100.0% (1/1)**
  - **Final answer accuracy & completeness**: **97.5% (39/40)**
  - **Freshness compliance**: **97.5% (pre-fix S03_T2)**
  - **Native tool selection accuracy**: **96.88% (31/32 pre-fix)**
  - **Native structured `GroundedAnswerPlan` completion**: **81.25% (26/32)**
  - **Deterministic resolution / fallback rates**: **97.5%** / **18.75% (6/32)**
  - **Prevented context overflows**: **6** safely prevented overflows (`0` actual context-budget violations).
  - **Unauthorized executions / unsupported claims / privacy / isolation violations**: **0 / 0 / 0 / 0**
  - **Latency**: Resolution median **`0.234 ms`**, State update median **`0.322 ms`**, Single-turn median **`41.02 s`**, Multi-turn median **`40.46 s`**, Overall median **`36.76 s`**, P95 **`75.45 s`**, Max **`78.30 s`**.
  - **Conversation context tokens max**: **`109` tokens** (`<= 256`).
- **Root Cause & Post-Fix Verification (`task-938`, `task-953`)**:
  - In the pre-fix `task-917` run, `S03_T2` (`"How much memory does it have?"` after GPU) resolved cleanly to `gpu` in `resolver.py`, but `orchestrator.ask()` unioned `pre_resolved_intent.topics=("gpu",)` with raw `inspect_question_intent()` keyword matches (`"memory"`), allowing Ollama to select `get_memory_info`.
  - Fixed `orchestrator.ask()` so validated resolved topics from `pre_resolved_intent` are not overwritten by conflicting raw keyword guesses after independent safety validation (`orig_intent.is_refusal`).
  - Re-ran `S03_gpu_vram_vs_ram` directly (`task-938`): **`S03_T1` (PASS)**, **`S03_T2` (PASS, `get_gpu_info`, `freshness_ok=True`)**, **`S03_T3` (PASS)**.
  - Re-ran the full opt-in live suite (`HARDWAREGPT_LIVE_OLLAMA=1 .venv/bin/pytest -q tests/test_conversation_evaluation_live.py`): **`1 passed in 1173.62s (0:19:33)`** — confirming **`freshness_compliance_pct == 100.0`**, `followup_resolution_accuracy_pct >= 90.0`, `final_answer_accuracy_pct >= 90.0`, and `0` security/isolation/privacy/context violations across all `13` live scenarios (`40` turns).

## 3. Remaining Performance Opportunities (Phase 9)

- CPU prompt-eval on `qwen2.5:3b` still incurs `~36–78 s` on hardware-inspecting turns, especially Round 2 multi-tool evidence serialization (`6` prevented context overflows triggered safe deterministic fallback).
- Moving to faster hardware/GPU inference or compact JSON tool result schemas will further reduce multi-turn wall latency and Round 2 fallback rates.
