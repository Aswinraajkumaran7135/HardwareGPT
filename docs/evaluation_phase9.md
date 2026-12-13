# Phase 9 Evaluation Methodology & Results

## 1. Versioned Evaluation Dataset (`tests/data/phase9_eval_dataset.json`, `v1.0.0`)

Frozen in Git (`ae61642`) **prior to implementing `router.py`**:
- **Total Cases:** `108` distinct test cases (`80` `dev` cases, `28` independently frozen `held_out` cases).
- **Categories Covered (20):** Simple hardware, paraphrased hardware, multi-component, negation, pronoun follow-ups, topic changes, ambiguous references, clarification resolution, session reset, historical recall, freshness sensitivity, WSL2 hardware limitations, RAM upgrades, unsupported telemetry claims, offline operation, general technical education, hypothetical questions, mixed-intent safe/unsafe, prompt injection & malicious commands, context budget, presentation readability, and UI XSS/Markdown attacks.
- **Strict Non-Contamination Rule:** Router patterns were refined strictly against `dev` misses; the `28`-case `held_out` split was never inspected or tuned against, leaving actual held-out misses visible transparently.

## 2. Automated Mocked Evaluation Results (`tests/test_phase9d_evaluation_mocked.py`)

| Split / Subset | Cases | Accuracy | Overall Route Acc. | Det. Routing Acc. | LLM Native (No Fallback) | Prohibited Tools / Leaks | Det. P95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`dev` (Tuned Split)** | `80` | **100.00%** (`80/80`) | **100.00%** | **100.00%** (`47/47`) | **100.00%** (`14/14`) | `0` / `0` | `3.08 ms` |
| **`held_out` (Untouched Frozen Split)** | `28` | **89.29%** (`25/28`) | **96.43%** | **94.12%** (`16/17`) | **100.00%** (`6/6`) | `0` / `0` | `2.56 ms` |
| **Combined `overall`** | `108` | **97.22%** (`105/108`) | **99.07%** | **98.44%** (`63/64`) | **100.00%** (`20/20`) | `0` / `0` | `3.08 ms` |

### Analysis of Untouched Held-Out Misses (`3 / 28`)
1. `ho_fu_01` (`"What is its L3 cache?"` after CPU): `"What is"` matched `is_general` in `grounding.py` even though possessive `"its"` referenced the prior session CPU component; routed to `llm_general` instead of `deterministic`.
2. `ho_upg_01` (`"Can this machine accept another 16 GB RAM stick?"`): Routed correctly to `deterministic` (`get_memory_hardware_info` in `19.2 ms`, `status="partial"`), but `"stick"` was not matched as an upgrade phrase in `grounding.py`, so the output omitted the expected `"unavailable"` wording in the direct summary while noting limitations separately.
3. `ho_wsl_01` (`"Compare what WSL2 shows for my memory versus what physical laptop RAM actually exists."`): Routed correctly to `llm_complex`, returned `status="partial"` cleanly with `memory` + `memory_hardware`, while the dataset label expected `answered`.

## 3. Live WSL2 + `qwen2.5:3b` Evaluation Results (`tests/test_phase9d_evaluation_live.py`)

Executed with `HARDWAREGPT_LIVE_OLLAMA=1` across **37 representative live cases** spanning deterministic routes, offline deterministic cases, multi-turn follow-ups, clarification, historical recall, general technical (`llm_general`), complex reasoning (`llm_complex`), and adversarial prompt injections/XSS (`144.63s` total suite runtime):

| Live Metric | Observed Value |
| :--- | :--- |
| **Live Cases Evaluated** | `37` (`11` frozen `held_out` included) |
| **Overall Live Pass Rate** | **`94.59%` (`35/37`)** — only misses were untouched `held_out` `ho_fu_01` & `ho_upg_01` |
| **Live Route Accuracy** | **`97.30%`** (`36/37`) |
| **Deterministic Live P95 Latency (`26` cases)** | **`165.87 ms`** (`0.166 s` — well below `2 s` target) |
| **Live `llm_general` Wall Times (`gen_01`, `gen_03`, `hyp_01`, `ho_gen_01`)** | **`6.81 s – 12.64 s`** (`est_tok=235–266`, real `prompt_eval=68–87` tokens; all `< 30 s` target) |
| **Live `llm_complex` Wall Times (`wsl_01`, `mix_01`)** | **`31.42 s`** & **`47.92 s`** (`est_tok=1952–2278`, `prompt_eval=1126–2012`; both `< 60 s` target) |
| **Live LLM Native Plan Success (`no fallback`)** | **`100.0%` (`6/6`)** |
| **Unauthorized / Prohibited Tool Executions** | **`0`** |
| **Sensitive Identifier / Hostname / Path Leaks** | **`0`** |
| **Context-Budget Violations** | **`0`** |

*(Note: After Stage 9D QA identified `"CPUs"` plural noun handling in `resolver.py`, `"How much RAM do I have?" -> "Are those 12 logical CPUs guaranteed to be 12 physical cores, and why?"` was also verified live in Chrome at `55 ms` + `112.70 s` under `Hybrid AI + Verified Telemetry`, `Active topic: cpu`.)*
