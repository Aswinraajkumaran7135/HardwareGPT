"""Focused Phase 6 acceptance audit regression tests."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from hardwaregpt import cli
from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.evaluation import PHASE6_EVAL_SUITE, grade_eval_case
from hardwaregpt.ai.grounding import (
    inspect_question_intent,
    normalize_tool_outputs,
    validate_and_render_answer,
)
from hardwaregpt.ai.models import GroundedAnswerPlan
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.llm.client import OllamaClient
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal
from hardwaregpt.security.audit_log import SecurityAuditLogger
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.tools.dispatcher import ToolDispatcher, ToolDispatchResponse


class _AuditStubDispatcher(ToolDispatcher):
    def __init__(self) -> None:
        super().__init__(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )
        self.called_tools: list[str] = []

    def dispatch(self, tool_id: object, arguments=None, *, timeout_budget_seconds: float | None = None):
        if tool_id == "get_environment_info":
            self.called_tools.append("get_environment_info")
            return ToolDispatchResponse(
                ok=True,
                tool_id="get_environment_info",
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data={
                    "hostname": "CORP-SECRET-LAPTOP-99",
                    "kernel_release": "6.6.87-microsoft-standard-WSL2",
                    "kernel_version": "#1 SMP",
                    "architecture": "x86_64",
                    "is_wsl": True,
                    "wsl_version": "2",
                    "scope": "wsl_virtual_guest",
                    "scope_note": "WSL2 guest.",
                },
            )
        if tool_id == "get_storage_info":
            self.called_tools.append("get_storage_info")
            return ToolDispatchResponse(
                ok=True,
                tool_id="get_storage_info",
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data={
                    "block_devices": [
                        {
                            "name": "sdd",
                            "size_bytes": 1099511627776,
                            "device_type": "disk",
                            "mountpoint": "/",
                            "is_virtual_disk": True,
                        }
                    ],
                    "filesystems": [
                        {
                            "source": "/dev/sdd",
                            "target": "/",
                            "size_bytes": 1000 * 1024**3,
                            "used_bytes": 100 * 1024**3,
                            "available_bytes": 900 * 1024**3,
                            "capacity_percent": "10%",
                            "classification": "wsl_virtual_root",
                        },
                        {
                            "source": "C:\\",
                            "target": "/mnt/c/Users/PrivateUser",
                            "size_bytes": 500 * 1024**3,
                            "used_bytes": 400 * 1024**3,
                            "available_bytes": 100 * 1024**3,
                            "capacity_percent": "80%",
                            "classification": "windows_host_drive",
                        },
                    ],
                    "scope": "wsl_virtual_guest",
                    "notes": [],
                },
            )
        if tool_id == "get_cpu_info":
            self.called_tools.append("get_cpu_info")
            return ToolDispatchResponse(
                ok=True,
                tool_id="get_cpu_info",
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data={
                    "architecture": "x86_64",
                    "model_name": "Intel Core i7-10810U",
                    "logical_cpus": 12,
                    "scope": "wsl_virtual_guest",
                    "notes": [],
                },
            )
        return super().dispatch(tool_id, arguments, timeout_budget_seconds=timeout_budget_seconds)


class _RecordingClient:
    def __init__(self, responses: list[LLMResponse], *, delay_s: float = 0.0) -> None:
        self.config = LLMConfig()
        self._responses = list(responses)
        self._delay_s = delay_s
        self.seen_messages: list[list[dict[str, str]]] = []
        self.unloaded = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        self.seen_messages.append([{"role": m.role, "content": m.content} for m in messages])
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return self._responses.pop(0)

    def unload_model(self, *, timeout_seconds: float = 1.5) -> bool:
        self.unloaded += 1
        return True


def test_hostname_and_windows_mount_paths_excluded_from_llm_context_and_logs() -> None:
    client = _RecordingClient(
        responses=[
            LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=(
                    ToolCallProposal(name="get_environment_info", arguments={}),
                    ToolCallProposal(name="get_storage_info", arguments={}),
                ),
                done=True,
                metrics=InferenceMetrics(total_wall_ms=5.0),
            ),
            LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content='{"answer_kind":"device_fact","cited_fact_ids":["environment.is_wsl","storage.fs.0.size_gib"]}',
                done=True,
                metrics=InferenceMetrics(total_wall_ms=5.0),
            ),
        ]
    )
    disp = _AuditStubDispatcher()
    audit = SecurityAuditLogger(approved_tool_ids=frozenset({"ai_ask_orchestration"}))
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, audit_logger=audit)

    env = orch.ask("Check my WSL environment and storage")
    assert env.answer_status == "answered"

    # Verify Round 2 messages sent to Ollama omit BOTH hostname AND Windows mount path
    round2_wire = " ".join(m["content"] for m in client.seen_messages[1])
    assert "CORP-SECRET-LAPTOP-99" not in round2_wire
    assert "PrivateUser" not in round2_wire
    assert "/mnt/c/Users" not in round2_wire

    # Final envelope also omits hostname and Windows mount path
    env_json = env.model_dump_json()
    assert "CORP-SECRET-LAPTOP-99" not in env_json
    assert "/mnt/c/Users/PrivateUser" not in env_json

    # Audit log scrubber strips /mnt/ paths cleanly
    ev = audit.record(
        tool_id="ai_ask_orchestration",
        status="rejected",
        rejection_reason="Rejected /mnt/c/Users/PrivateUser/secret access",
    )
    assert "PrivateUser" not in (ev.rejection_reason or "")
    assert "[REDACTED_PATH]" in (ev.rejection_reason or "")


@pytest.mark.parametrize(
    "unsafe_claim",
    [
        "Your laptop supports additional RAM.",
        "Your computer has a dedicated graphics card.",
        "Your motherboard supports DDR5.",
        "Your physical SSD is healthy.",
        "Your BIOS is outdated.",
    ],
)
def test_non_numeric_unsupported_device_prose_rejected_in_general_explanation_and_summary_note(
    unsafe_claim: str,
) -> None:
    report, evidence, caps = normalize_tool_outputs(
        [
            (
                "get_cpu_info",
                {
                    "architecture": "x86_64",
                    "model_name": "Intel Core i7-10810U",
                    "logical_cpus": 12,
                    "scope": "wsl_virtual_guest",
                    "notes": [],
                },
            )
        ]
    )
    intent = inspect_question_intent("What processor do I have?")

    # Test BOTH general_explanation and summary_note on device telemetry answer
    plan = GroundedAnswerPlan(
        answer_kind="device_fact",
        cited_fact_ids=("cpu.model_name",),
        general_explanation=unsafe_claim,
        summary_note=unsafe_claim,
    )
    _status, text, _c, _s, _l, warns = validate_and_render_answer(
        intent=intent,
        plan=plan,
        report=report,
        evidence=evidence,
        capabilities=caps,
    )
    assert unsafe_claim not in text
    assert any("general_explanation" in w for w in warns)
    assert any("summary_note" in w for w in warns)

    # Also test when no telemetry ran (general technical question)
    empty_rep, empty_ev, empty_caps = normalize_tool_outputs(())
    gen_intent = inspect_question_intent("What is DDR memory?")
    gen_plan = GroundedAnswerPlan(
        answer_kind="general_technical",
        general_explanation=unsafe_claim,
        summary_note=unsafe_claim,
    )
    _gst, gen_text, _gc, _gs, _gl, gwarns = validate_and_render_answer(
        intent=gen_intent,
        plan=gen_plan,
        report=empty_rep,
        evidence=empty_ev,
        capabilities=empty_caps,
    )
    assert unsafe_claim not in gen_text
    assert any("Rejected unsupported device-specific claims" in w for w in gwarns)


def test_reconciled_240s_deadline_cap_and_no_overrun_or_concurrent_unload_interference() -> None:
    assert OrchestrationConfig().overall_deadline_s == 120.0
    assert OrchestrationConfig(overall_deadline_s=240.0).overall_deadline_s == 240.0
    with pytest.raises(ValueError):
        OrchestrationConfig(overall_deadline_s=240.1)

    # When request takes longer than deadline, no tool executes afterwards & synchronous unload is skipped
    slow_client = _RecordingClient(
        responses=[
            LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),),
                done=True,
                metrics=InferenceMetrics(total_wall_ms=650.0),
            ),
        ],
        delay_s=0.65,
    )
    disp = _AuditStubDispatcher()
    orch = HardwareAssistantOrchestrator(
        client=slow_client,
        dispatcher=disp,
        config=OrchestrationConfig(overall_deadline_s=0.6, keep_alive="60s", unload_on_error=True),
    )
    env = orch.ask("What processor do I have?")
    assert disp.called_tools == []  # Timed out before executing tool batch!
    assert slow_client.unloaded == 0  # Skipped unload when remaining <= 0.25s to avoid deadline overrun
    assert any("Skipped synchronous model unload" in w for w in env.warnings)

    # OllamaClient.unload_model never interferes when semaphore is already held by another request
    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)
    try:
        client = OllamaClient(concurrency_semaphore=sem)
        assert client.unload_model(timeout_seconds=1.0) is False
    finally:
        sem.release()


def test_non_circular_scorer_separates_native_failure_from_fallback() -> None:
    cpu_spec = next(s for s in PHASE6_EVAL_SUITE if s.case_id == "Q02_cpu_topology")
    # Build a fallback answer that mentions "cpu" keyword only without actual logical count
    client = _RecordingClient(
        responses=[
            LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),),
                done=True,
            ),
            LLMResponse(ok=True, model="qwen2.5:3b", content="not valid json", done=True),
            LLMResponse(ok=True, model="qwen2.5:3b", content="still not json", done=True),
        ]
    )
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=_AuditStubDispatcher())
    env = orch.ask(cpu_spec.question)
    res = grade_eval_case(cpu_spec, env)

    assert res.used_deterministic_fallback is True
    assert res.native_plan_valid is False  # Never counts deterministic recovery as native model success!
    assert res.fallback_reason is not None


def test_offline_cli_inspection_modes_work_independently_of_ollama(monkeypatch, capsys) -> None:
    # Make OllamaClient socket connections fail immediately even if server is running
    def _fail_open(self):
        raise OSError("Simulated offline Ollama")

    monkeypatch.setattr("hardwaregpt.llm.client.OllamaClient._open_connection", _fail_open)

    # AI --ask returns explicit safe error JSON when Ollama unreachable
    assert cli.main(["--ask", "What processor do I have?", "--json"]) == 1
    ask_out = capsys.readouterr().out
    assert "OllamaUnavailableError" in ask_out

    # Deterministic Phase 1-4 CLI commands work 100% independently of Ollama!
    for argv in (
        ["--section", "cpu"],
        ["--view", "summary"],
        ["--view", "capabilities"],
        ["--list-tools"],
    ):
        assert cli.main(argv) == 0
        out = capsys.readouterr().out
        assert len(out) > 20
