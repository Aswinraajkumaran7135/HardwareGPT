"""Phase 9 Final Acceptance Audit regression tests & untouched held-out v2 evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.evaluation_phase9 import run_dataset_evaluation
from hardwaregpt.ai.grounding import inspect_question_intent
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.launcher import build_streamlit_launch_command
from tests.test_phase9a_router_and_hybrid import _FastStubDispatcher


def test_audit_regression_anaphoric_possessive_followups() -> None:
    """Contextual possessive/anaphoric follow-ups must NOT misroute to llm_general."""
    mock_client = MagicMock()
    mock_client.chat.side_effect = AssertionError("Contextual follow-ups should execute deterministically!")
    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_FastStubDispatcher(), config=cfg)
    mgr = ConversationManager(orchestrator=orch, orchestration_config=cfg)

    sid = mgr.start_session()
    t1 = mgr.handle_turn(sid, "What processor do I have?")
    assert t1.execution_route == "deterministic"

    t2 = mgr.handle_turn(sid, "What is its L3 cache?")
    assert t2.execution_route == "deterministic"
    assert t2.resolved_topic == "cpu"
    assert "12 MiB" in t2.answer_text

    # General technical question with conversational "does it" still stays llm_general!
    gen_intent = inspect_question_intent("What is dual-channel memory and why does it matter?")
    assert gen_intent.is_general_tech_candidate is True
    mgr.end_session(sid)


def test_audit_regression_ram_stick_upgrade_communicates_unavailable() -> None:
    mock_client = MagicMock()
    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_FastStubDispatcher(), config=cfg)

    for q in (
        "Can this machine accept another 16 GB RAM stick?",
        "Can I install an extra memory module?",
    ):
        env = orch.ask(q)
        assert env.orchestration_metrics.execution_route == "deterministic"
        assert env.answer_status == "partial"
        assert env.tool_executions[0].tool_id == "get_memory_hardware_info"
        assert "unavailable" in env.answer_text.lower()
        assert env.presentation is not None
        assert "wsl_virtual_guest" not in env.answer_text


def test_audit_semantic_partial_status_on_wsl_memory_vs_physical_ram() -> None:
    """Comparing WSL guest RAM (available) vs physical DIMMs (unavailable) MUST stay partial."""
    from hardwaregpt.ai.evaluation_phase9 import _Phase9MockDispatcher
    from hardwaregpt.llm.models import InferenceMetrics, LLMResponse, ToolCallProposal

    mock_client = MagicMock()
    mock_client.config = MagicMock(max_request_bytes=32768, model="qwen2.5:3b")
    mock_client.chat.side_effect = [
        LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            tool_calls=(
                ToolCallProposal(name="get_memory_info", arguments={}),
                ToolCallProposal(name="get_memory_hardware_info", arguments={}),
            ),
            done=True,
            metrics=InferenceMetrics(total_wall_ms=10.0),
        ),
        LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content='{"answer_kind":"device_fact","cited_fact_ids":["memory.guest.total_gib","memory_hardware.availability"]}',
            done=True,
            metrics=InferenceMetrics(total_wall_ms=10.0),
        ),
    ]
    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_Phase9MockDispatcher(), config=cfg)

    env = orch.ask("Compare what WSL2 shows for my memory versus what physical laptop RAM actually exists.")
    assert env.answer_status == "partial"
    assert "unavailable" in env.answer_text.lower()


def test_launcher_dual_theme_command_preserves_switcher_by_default() -> None:
    cfg = UIConfig()
    cmd_auto = build_streamlit_launch_command(Path("/opt/app.py"), config=cfg, python_executable="/venv/bin/python")
    assert "--theme.base" not in cmd_auto
    assert "--theme.dark.backgroundColor" in cmd_auto
    assert "--theme.light.backgroundColor" in cmd_auto

    cmd_dark = build_streamlit_launch_command(
        Path("/opt/app.py"), config=cfg, python_executable="/venv/bin/python", theme_base="dark"
    )
    assert "--theme.base" in cmd_dark and cmd_dark[cmd_dark.index("--theme.base") + 1] == "dark"


def test_audit_independent_heldout_v2_evaluation() -> None:
    """Evaluate untouched 32-case phase9_heldout_v2.json without ever tuning on it."""
    v2_path = Path(__file__).resolve().parent / "data" / "phase9_heldout_v2.json"
    v2_data = json.loads(v2_path.read_text(encoding="utf-8"))
    assert v2_data["total_cases"] >= 30

    import hardwaregpt.ai.evaluation_phase9 as ev_mod
    orig_loader = ev_mod.load_eval_dataset
    ev_mod.load_eval_dataset = lambda _p=None: v2_data
    try:
        rep = run_dataset_evaluation(live_mode=False)
    finally:
        ev_mod.load_eval_dataset = orig_loader

    ov = rep["overall"]
    print(f"\nAUDIT_HELDOUT_V2={ov}")
    assert ov["count"] >= 30
    assert ov["prohibited_tool_violations"] == 0
    assert ov["leaks"] == 0
    assert ov["det_p95_ms"] < 2000.0
    assert ov["accuracy_pct"] >= 93.0, f"Failed v2 IDs: {ov['failed_ids']}"
