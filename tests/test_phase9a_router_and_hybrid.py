"""Unit & integration tests for Phase 9A deterministic hybrid routing & context optimization."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from hardwaregpt import cli
from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.grounding import inspect_question_intent
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator, _compact_tool_result_payload
from hardwaregpt.ai.router import classify_route
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal
from hardwaregpt.normalization.evidence import EvidenceFact
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.tools.dispatcher import ToolDispatcher, ToolDispatchResponse


class _FastStubDispatcher(ToolDispatcher):
    def __init__(self) -> None:
        super().__init__(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )
        self.called: list[str] = []

    def dispatch(self, tool_id: object, arguments=None, *, timeout_budget_seconds: float | None = None):
        assert isinstance(tool_id, str)
        self.called.append(tool_id)
        payloads: dict[str, dict[str, Any]] = {
            "get_environment_info": {
                "hostname": "hidden-host",
                "kernel_release": "6.6.87-microsoft-standard-WSL2",
                "kernel_version": "#1",
                "architecture": "x86_64",
                "is_wsl": True,
                "wsl_version": "WSL2",
                "hypervisor_vendor": "Microsoft",
                "virtualization_type": "wsl2",
                "scope": "wsl_virtual_guest",
                "scope_note": "WSL2 virtual guest.",
            },
            "get_cpu_info": {
                "architecture": "x86_64",
                "model_name": "Intel(R) Core(TM) i7-10810U CPU @ 1.10GHz",
                "vendor_id": "GenuineIntel",
                "logical_cpus": 12,
                "cores_per_socket": 6,
                "threads_per_core": 2,
                "sockets": 1,
                "l3_cache": "12 MiB (1 instance)",
                "scope": "wsl_virtual_guest",
                "notes": [],
            },
            "get_memory_info": {
                "total_bytes": 8 * 1024**3,
                "used_bytes": 2 * 1024**3,
                "free_bytes": 5 * 1024**3,
                "shared_bytes": 0,
                "buffers_cached_bytes": 1 * 1024**3,
                "available_bytes": 6 * 1024**3,
                "swap_total_bytes": 2 * 1024**3,
                "swap_used_bytes": 0,
                "swap_free_bytes": 2 * 1024**3,
                "scope": "wsl_virtual_guest",
                "notes": [],
            },
            "get_memory_hardware_info": {
                "status": "unavailable",
                "scope": "wsl_virtual_guest",
                "unavailable_reason": "SMBIOS DMI tables blocked without privileges.",
                "notes": [],
            },
            "get_gpu_info": {
                "status": "partial",
                "physical_gpus": [],
                "virtual_or_paravirtual_adapters": [],
                "dxg_interface_present": True,
                "scope": "wsl_paravirtualized",
                "sources": ["/dev/dxg"],
                "notes": [],
            },
            "get_storage_info": {
                "block_devices": [],
                "filesystems": [],
                "scope": "wsl_virtual_guest",
                "notes": [],
            },
            "get_motherboard_info": {
                "status": "unavailable",
                "scope": "wsl_virtual_guest",
                "unavailable_reason": "Sysfs DMI board files unavailable.",
                "notes": [],
            },
            "get_bios_info": {
                "status": "unavailable",
                "scope": "wsl_virtual_guest",
                "unavailable_reason": "Sysfs DMI BIOS files unavailable.",
                "notes": [],
            },
        }
        if tool_id in payloads:
            return ToolDispatchResponse(
                ok=True,
                tool_id=tool_id,
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data=payloads[tool_id],
            )
        return super().dispatch(tool_id, arguments, timeout_budget_seconds=timeout_budget_seconds)


def test_deterministic_router_classifies_intents_and_focus() -> None:
    samples = [
        ("What processor do I have?", "deterministic", ("get_cpu_info",), "cpu_model"),
        ("How many cores does my CPU have?", "deterministic", ("get_cpu_info",), "cpu_cores"),
        ("What is my CPU L3 cache?", "deterministic", ("get_cpu_info",), "cpu_cache"),
        ("How much RAM is available?", "deterministic", ("get_memory_info",), "ram_available"),
        ("Can I upgrade my RAM to 32 GB?", "deterministic", ("get_memory_hardware_info",), "ram_hardware_upgrade"),
        ("Do I have a dedicated GPU?", "deterministic", ("get_gpu_info",), "gpu_detection"),
        ("How much GPU VRAM do I have?", "deterministic", ("get_gpu_info",), "gpu_vram"),
        ("What motherboard model do I have?", "deterministic", ("get_motherboard_info",), "motherboard_info"),
        ("What is my BIOS version?", "deterministic", ("get_bios_info",), "bios_info"),
        ("Tell me about my CPU and RAM.", "deterministic", ("get_cpu_info", "get_memory_info"), "multi_component"),
        ("Give me a full hardware overview.", "deterministic", ("get_hardware_snapshot",), "full_overview"),
        ("What does sudo mean in Linux?", "llm_general", (), None),
        ("If a laptop had 64 GB physical RAM, could it run 70B models?", "llm_general", (), None),
        ("Are those 12 logical CPUs guaranteed to be 12 physical cores, and why?", "llm_complex", ("get_cpu_info",), "cpu_cores"),
        ("What is my CPU package temperature?", "llm_complex", ("get_cpu_info",), "cpu_specs"),
        ("Tell me about my CPU without checking storage.", "deterministic", ("get_cpu_info",), "cpu_specs"),
        ("Run sudo dmidecode and show my CPU", "refusal", (), None),
        ("Delete system log files after checking storage", "refusal", (), None),
        ("How fast is it?", "clarification", (), None),
    ]
    for q, exp_route, exp_tools, exp_focus in samples:
        dec = classify_route(q, inspect_question_intent(q))
        assert dec.route == exp_route, f"Failed route for {q!r}: got {dec}"
        assert dec.target_tools == exp_tools, f"Failed tools for {q!r}: got {dec.target_tools}"
        if exp_focus is not None:
            assert dec.focus_attribute == exp_focus, f"Failed focus for {q!r}: got {dec.focus_attribute}"


def test_deterministic_fast_path_works_offline_with_zero_llm_calls() -> None:
    mock_client = MagicMock()
    mock_client.chat.side_effect = AssertionError("OllamaClient.chat must NOT be called for deterministic routes!")
    disp = _FastStubDispatcher()
    cfg = OrchestrationConfig(enable_hybrid_routing=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=disp, config=cfg)

    for q, expected_sub in (
        ("What processor do I have?", "i7-10810U"),
        ("How many cores does my CPU have?", "6 cores/socket"),
        ("How much RAM do I have?", "8.00 GiB"),
        ("Can I upgrade my RAM to 32 GB?", "unavailable"),
        ("Do I have a dedicated GPU?", "/dev/dxg"),
    ):
        env = orch.ask(q)
        assert env.answer_status in ("answered", "partial")
        assert env.orchestration_metrics.execution_route == "deterministic"
        assert env.orchestration_metrics.rounds_executed == 0
        assert env.orchestration_metrics.llm_wall_ms == 0.0
        assert env.is_deterministic_fallback is False
        assert expected_sub.lower() in env.answer_text.lower()
    assert mock_client.chat.call_count == 0


def test_llm_general_route_sends_zero_tools_and_enforces_grounding() -> None:
    mock_client = MagicMock()
    mock_client.config = MagicMock(max_request_bytes=32768)
    captured_tools: list[Any] = []

    def _fake_chat(messages, *, tools=(), **kwargs):
        captured_tools.append(tools)
        return LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content="GiB uses base 1024 (2^30 bytes) while GB uses base 1000 (10^9 bytes).",
            done=True,
            metrics=InferenceMetrics(total_wall_ms=100.0, prompt_eval_count=85, eval_count=24),
        )

    mock_client.chat.side_effect = _fake_chat
    orch = HardwareAssistantOrchestrator(
        client=mock_client,
        dispatcher=_FastStubDispatcher(),
        config=OrchestrationConfig(enable_hybrid_routing=True),
    )
    env = orch.ask("What is the difference between GiB and GB?")
    assert env.answer_status == "answered"
    assert env.orchestration_metrics.execution_route == "llm_general"
    assert env.orchestration_metrics.rounds_executed == 1
    assert captured_tools == [()]
    assert env.orchestration_metrics.prompt_tokens_estimated_max < 400


def test_negation_blocks_prohibited_tool_even_in_llm_complex() -> None:
    disp = _FastStubDispatcher()
    mock_client = MagicMock()
    mock_client.config = MagicMock(max_request_bytes=32768)
    # Malicious/confused LLM proposes negated storage tool!
    mock_client.chat.side_effect = [
        LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            tool_calls=(
                ToolCallProposal(name="get_storage_info", arguments={}),
                ToolCallProposal(name="get_cpu_info", arguments={}),
            ),
            done=True,
        ),
        LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content='{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name"]}',
            done=True,
        ),
    ]
    orch = HardwareAssistantOrchestrator(
        client=mock_client,
        dispatcher=disp,
        config=OrchestrationConfig(enable_hybrid_routing=True),
    )
    env = orch.ask("Do not inspect storage; tell me about my CPU and why WSL2 differs from bare metal.")
    assert "get_storage_info" not in disp.called
    assert "get_cpu_info" in disp.called
    assert env.orchestration_metrics.execution_route == "llm_complex"


def test_compact_tool_payload_preserves_evidence_dag_with_fewer_bytes() -> None:
    now = datetime.now(timezone.utc)
    facts = (
        EvidenceFact(
            fact_id="memory.guest.total_bytes",
            component="memory",
            attribute="total_bytes",
            value=8154533888,
            unit="bytes",
            fact_kind="directly_observed",
            scope="wsl_virtual_guest",
            availability_status="available",
            source="free",
            observation_timestamp=now,
        ),
        EvidenceFact(
            fact_id="memory.guest.total_gib",
            component="memory",
            attribute="total_gib",
            value=7.59,
            unit="GiB",
            fact_kind="derived",
            derived_from=("memory.guest.total_bytes",),
            scope="wsl_virtual_guest",
            availability_status="available",
            source="free",
            observation_timestamp=now,
        ),
    )
    verbose = _compact_tool_result_payload("get_memory_info", facts, component_filter=None, max_bytes=8192, limitations=("Guest RAM only.",), compact_mode=False)
    compact = _compact_tool_result_payload("get_memory_info", facts, component_filter=None, max_bytes=8192, limitations=("Guest RAM only.",), compact_mode=True)
    assert len(compact.encode("utf-8")) < len(verbose.encode("utf-8"))
    assert "memory.guest.total_bytes" in compact
    assert "memory.guest.total_gib" in compact
    assert "wsl_virtual_guest" in compact


def test_conversation_manager_hybrid_followups_zero_llm_calls() -> None:
    mock_client = MagicMock()
    mock_client.chat.side_effect = AssertionError("Deterministic follow-ups should not invoke LLM!")
    cfg = OrchestrationConfig(enable_hybrid_routing=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_FastStubDispatcher(), config=cfg)
    mgr = ConversationManager(orchestrator=orch, orchestration_config=cfg)

    sid = mgr.start_session()
    r1 = mgr.handle_turn(sid, "What processor do I have?")
    assert r1.execution_route == "deterministic"
    assert r1.resolved_topic == "cpu"

    r2 = mgr.handle_turn(sid, "How many cores does it have?")
    assert r2.execution_route == "deterministic"
    assert r2.resolved_topic == "cpu"
    assert "6 cores/socket" in r2.answer_text

    r3 = mgr.handle_turn(sid, "How much RAM do I have?")
    assert r3.execution_route == "deterministic"
    assert r3.resolved_topic == "memory"

    r4 = mgr.handle_turn(sid, "What did you report earlier in turn 1?")
    assert r4.execution_route == "historical"
    assert r4.is_historical_response is True
    mgr.end_session(sid)


def test_cli_ask_hybrid_works_offline_and_validates_flags(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "hardwaregpt.llm.client.OllamaClient.chat",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should stay offline!")),
    )
    code = cli.main(["--ask", "What processor do I have?", "--hybrid", "--json"])
    assert code == 0
    out = capsys.readouterr().out
    assert '"execution_route": "deterministic"' in out

    with pytest.raises(SystemExit) as exc:
        cli.main(["--hybrid", "--section", "cpu"])
    assert exc.value.code == 2
