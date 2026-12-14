# Phase 9 Controlled Performance Benchmarks (Phase 8 Baseline `bcd8ac1` vs. Phase 9)

All measurements ran on the exact same machine (`Intel Core i7-10810U`, 12 vCPUs exposed to WSL2 Ubuntu, ~`7.59 GiB` guest RAM, `2.00 GiB` swap, `qwen2.5:3b` `Q4_K_M` CPU-only Ollama `0.40.22` at `http://127.0.0.1:11434`, `num_ctx=4096`).

## 1. Controlled 8-Case Head-to-Head Comparison

| ID | Prompt | Phase 8 (`bcd8ac1`) Latency / Rounds / Tokens | Phase 9 Hybrid Latency / Route / Rounds | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| `cold_cpu` | *"What processor do I have?"* | `63.52 s` (`2` rounds, `est=2500`, `eval=1485`) | **`15.41 ms`** (`deterministic`, `0` rounds) | **`4,122x`** |
| `warm_cpu_cores` | *"How many cores does my CPU have?"* | `39.20 s` (`2` rounds, `est=2504`, `eval=1489`) | **`13.95 ms`** (`deterministic`, `0` rounds) | **`2,810x`** |
| `warm_ram` | *"How much RAM do I have?"* | `36.62 s` (`2` rounds, `est=2500`, `eval=1428`) | **`12.27 ms`** (`deterministic`, `0` rounds) | **`2,984x`** |
| `warm_gpu` | *"Do I have a dedicated GPU?"* | `46.90 s` (`3` rounds, `est=3664`, `eval=2926`, fallback) | **`106.27 ms`** (`deterministic`, `0` rounds) | **`441x`** |
| `warm_mb` | *"What motherboard model do I have?"* | `37.12 s` (`2` rounds, `est=2763`, `eval=1528`) | **`93.90 ms`** (`deterministic`, `0` rounds) | **`395x`** |
| `warm_multi` | *"Tell me about my CPU and RAM."* | `78.92 s` (`2` rounds, `est=3692`, `eval=2110`, fallback) | **`24.47 ms`** (`deterministic`, `0` rounds) | **`3,225x`** |
| `warm_general` | *"What is the difference between GiB and GB?"* | `76.46 s` (`1` round, `est=2509`, `eval=704`) | **`21.44 s`** (`llm_general`, `1` round, `est=235`, `eval=70`) | **`3.57x` (`90%` fewer tokens)** |
| `followup_cores` | *"How many cores does it have?"* (after CPU) | `40.13 s` (`2` rounds, `est=2585`, `eval=1346`) | **`17.36 ms`** (`deterministic`, `0` rounds) | **`2,311x`** |

### Aggregate Summary (`n = 8`)
- **Median Latency:** `43,513.32 ms` (`43.51 s`) -> **`20.91 ms`** (`99.95%` reduction)
- **Deterministic Query P95 Latency:** `106.27 ms` (in `n=8` set; `165.87 ms` across `26` live deterministic cases — well below `< 2.0 s` target)
- **Total LLM Inference Rounds (`n=8`):** `16` rounds -> **`1` round** (`93.75%` LLM compute reduction)
- **Context Fallbacks:** `2 / 8` (`25%`) -> **`0 / 8` (`0%`)**

## 2. Resource, UI Startup, & Storage Footprint

- **Streamlit UI Wrapper RSS (`hardwaregpt --ui`):** Launcher `41,304 KiB` (~`40.3 MiB`), server `200 OK` at `http://127.0.0.1:8501`.
- **WSL2 RAM & Swap (`free -m`):** Idle baseline `7,171 MiB` avail (`0 MiB` swap used); post-live Ollama evaluation `5,008 MiB` avail with `qwen2.5:3b` loaded (`0 MiB` swap used).
- **Physical C:/D: Storage (`df -BG /mnt/c /mnt/d`):**
  - `C:\`: `146G` total, `6–7G` free (`96–97%` used, zero large project growth on `C:`).
  - `D:\`: `166G` total, `147–148G` free (`12%` used).
  - WSL `/`: `1007G` total, `5.2G` used, `951G` avail.
- **Benchmark Caveats:** Sample sizes reflect `n=8` head-to-head runs and `n=37` live runs (`n=26` deterministic, `n=6` live LLM). Cold CPU model load (`qwen2.5:3b` ~`1.80 GiB` first-turn inference) adds ~`40–70s` when unloaded from RAM, which is avoided completely for all deterministic routes.

## 3. Complex Browser Query Profiling (`112.70 s` Cold vs. `32.13 s` Warm)

Direct profiling of `T1: "How much RAM do I have?"` followed by `T2/T3: "Are those 12 logical CPUs guaranteed to be 12 physical cores, and why?"` against `qwen2.5:3b` established:
- **Deterministic Turn (`T1`):** `135.66 ms` (`route=deterministic`, `0` LLM calls).
- **Cold Complex Backend Turn (`T2`, after `keep_alive=60s` unload):** `93.31 s` (`93,305.59 ms`), comprising `30.17 ms` Python inspection + `93,260.24 ms` across `2` Ollama inference rounds (`est_tok=2,049`, `prompt_eval=1,190`, `eval_tok=110`, `fallback=False`); Streamlit two-stage UI rerun overhead brought end-to-end browser wall time to `112.70 s`.
- **Warm Complex Backend Turn (`T3`, model already resident in RAM):** **`32.13 s`** (`32,125.51 ms`), comprising `32,088.13 ms` across `2` rounds (`eval_tok=102`) — confirming ~`61.18 s` of latency stems from CPU disk-to-RAM loading of the `1.80 GiB` Q4_K_M weights rather than inspection or prompt construction.
