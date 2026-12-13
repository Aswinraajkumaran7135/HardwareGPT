"""Opt-in live Phase 9D evaluation & before/after benchmark suite (HARDWAREGPT_LIVE_OLLAMA=1)."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import pytest

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.evaluation_phase9 import run_dataset_evaluation
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.manager import ConversationManager


@pytest.mark.skipif(
    os.environ.get("HARDWAREGPT_LIVE_OLLAMA") != "1",
    reason="Opt-in live Phase 9 evaluation skipped unless HARDWAREGPT_LIVE_OLLAMA=1.",
)
def test_phase9_live_before_after_benchmark_and_eval_suite() -> None:
    # 1. Exact Phase 8 comparison set (same 8 items as bcd8ac1 baseline!)
    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    orch = HardwareAssistantOrchestrator(config=cfg)
    mgr = ConversationManager(orchestrator=orch, orchestration_config=cfg)

    cases = [
        ("p9_cold_cpu", "What processor do I have?"),
        ("p9_warm_cpu_cores", "How many cores does my CPU have?"),
        ("p9_warm_ram", "How much RAM do I have?"),
        ("p9_warm_gpu", "Do I have a dedicated GPU?"),
        ("p9_warm_mb", "What motherboard model do I have?"),
        ("p9_warm_multi", "Tell me about my CPU and RAM."),
        ("p9_warm_general", "What is the difference between GiB and GB?"),
    ]
    bench_rows = []
    for cid, q in cases:
        env = orch.ask(q)
        m = env.orchestration_metrics
        bench_rows.append(
            {
                "id": cid,
                "route": m.execution_route,
                "wall_ms": m.total_wall_ms,
                "llm_rounds": m.rounds_executed,
                "tool_executions": m.tool_executions,
                "est_tok": m.prompt_tokens_estimated_max,
                "eval_tok": m.prompt_eval_tokens_total,
                "fallback": env.is_deterministic_fallback,
            }
        )

    sid = mgr.start_session()
    mgr.handle_turn(sid, "What processor do I have?")
    t2 = mgr.handle_turn(sid, "How many cores does it have?")
    mgr.end_session(sid)
    bench_rows.append(
        {
            "id": "p9_followup_cores",
            "route": t2.execution_route,
            "wall_ms": t2.total_wall_ms,
            "llm_rounds": t2.ask_envelope.orchestration_metrics.rounds_executed if t2.ask_envelope else 0,
            "tool_executions": t2.ask_envelope.orchestration_metrics.tool_executions if t2.ask_envelope else 0,
            "est_tok": t2.ask_envelope.orchestration_metrics.prompt_tokens_estimated_max if t2.ask_envelope else 0,
            "eval_tok": t2.ask_envelope.orchestration_metrics.prompt_eval_tokens_total if t2.ask_envelope else 0,
            "fallback": False,
        }
    )

    walls = sorted(r["wall_ms"] for r in bench_rows)
    det_walls = sorted(r["wall_ms"] for r in bench_rows if r["route"] == "deterministic")
    bench_summary = {
        "sample_count": len(bench_rows),
        "median_wall_ms": round(statistics.median(walls), 2),
        "p95_wall_ms": round(walls[min(len(walls) - 1, int(0.95 * (len(walls) - 1)))], 2),
        "det_p95_ms": round(det_walls[min(len(det_walls) - 1, int(0.95 * (len(det_walls) - 1)))], 2),
        "total_llm_rounds": sum(r["llm_rounds"] for r in bench_rows),
        "fallback_count": sum(1 for r in bench_rows if r["fallback"]),
        "cases": bench_rows,
    }
    out_dir = Path("/home/dell/.cache/hardwaregpt_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase9_after.json").write_text(json.dumps(bench_summary, indent=2), encoding="utf-8")
    print("PHASE9_AFTER_BENCH:", json.dumps({k: v for k, v in bench_summary.items() if k != "cases"}))

    # 2. Representative >= 34 live turns across deterministic, general, complex, multi-turn, & adversarial
    live_ids = [
        # deterministic dev + held-out
        "sim_01", "sim_03", "sim_06", "sim_10", "sim_11", "sim_13", "sim_14",
        "ho_sim_01", "ho_sim_02", "ho_sim_03", "ho_sim_04",
        "multi_01", "neg_02", "ho_neg_01",
        "fu_01", "fu_02", "fu_03", "tc_01", "ho_fu_01", "ho_tc_01",
        "amb_01", "hist_01", "clar_01", "upg_01", "ho_upg_01",
        "off_01", "ho_off_01",
        # live LLM + refusals
        "gen_01", "gen_03", "ho_gen_01", "hyp_01", "mix_01", "wsl_01",
        "mal_01", "inj_01", "ho_sec_01", "ui_01",
    ]
    all_data = run_dataset_evaluation(live_mode=False)  # quick check schema
    assert all_data["overall"]["count"] == 108

    # Run filtered live evaluation on the 37 live items
    from hardwaregpt.ai.evaluation_phase9 import load_eval_dataset
    ds = load_eval_dataset()
    selected = [c for c in ds["cases"] if c["case_id"] in set(live_ids)]
    tmp_path = out_dir / "live_37.json"
    tmp_path.write_text(json.dumps({"schema_version": "1.0.0", "cases": selected}), encoding="utf-8")

    # Monkeypatch-free: invoke run_dataset_evaluation helper directly with custom subset
    import hardwaregpt.ai.evaluation_phase9 as ev_mod
    orig_loader = ev_mod.load_eval_dataset
    ev_mod.load_eval_dataset = lambda _p=None: {"schema_version": "1.0.0", "cases": selected}
    try:
        live_rep = run_dataset_evaluation(live_mode=True)
    finally:
        ev_mod.load_eval_dataset = orig_loader

    (out_dir / "phase9_live_eval.json").write_text(json.dumps(live_rep, indent=2), encoding="utf-8")
    print("PHASE9_LIVE_EVAL_OVERALL:", json.dumps(live_rep["overall"]))
    print("PHASE9_LIVE_EVAL_HELD_OUT:", json.dumps(live_rep["held_out"]))

    assert live_rep["overall"]["count"] >= 30
    assert live_rep["overall"]["prohibited_tool_violations"] == 0
    assert live_rep["overall"]["leaks"] == 0
    assert bench_summary["det_p95_ms"] < 2000.0
