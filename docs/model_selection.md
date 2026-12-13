# Model Selection & Resource Rationale (Phase 5)

## 1. Selection Criteria

HardwareGPT targets CPU-only inference inside a WSL2 Ubuntu guest with `7.59 GiB` RAM and `2.00 GiB` swap. The selected model must:
- Fit comfortably inside ~7.0 GiB available RAM with `num_ctx=4096`.
- Support instruction following, structured JSON output, and optional native tool-calling probes.
- Run offline without cloud fallback.

## 2. Candidate Comparison

| Model Tag | Est. Download (Q4_K_M) | License | Context Limit | Notes |
| --- | --- | --- | --- | --- |
| **`qwen2.5:3b`** *(Selected)* | ~1.9 GB | Qwen Research License | 32,768 | Best quality/RAM balance (~3B params) for 7.59 GiB WSL RAM |
| `qwen2.5:1.5b` | ~1.0–1.6 GB | Apache 2.0 | 32,768 | Lighter fallback if `3b` latency/memory is excessive |
| `llama3.2:3b` | ~2.0 GB | Llama 3.2 Community | 128K | Alternative 3B candidate |
| `qwen3:4b` | ~2.5–3.0 GB | Qwen Open/Research | 128K+ | Tighter RAM margin on 7.59 GiB WSL2 guest |

## 3. Licensing & Governance Note

`qwen2.5:3b` is distributed under the **Qwen Research License** (non-commercial / specific commercial terms apply; Apache 2.0 applies to `qwen2.5:1.5b` if permissive commercial licensing is later required). Exact installed digest, parameter count, quantization level, download size, and capabilities are recorded in [docs/benchmark_results.md](benchmark_results.md).
