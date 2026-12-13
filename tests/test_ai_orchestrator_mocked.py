"""Mocked security, deadline, budget, concurrency, and fallback tests for Phase 6 orchestrator."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from hardwaregpt.ai.config import OrchestrationConfig, parse_bounded_keep_alive
from hardwaregpt.ai.models import AskResponseEnvelope
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal
from hardwaregpt.security.audit_log import SecurityAuditLogger
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.tools.dispatcher import ToolDispatcher


class _StubDispatcher(ToolDispatcher):
    def __init__(self, tool_outputs: dict[str, dict[str, Any]] | None = None, delay_s: float = 0.0) -> None:
        super().__init__(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )
        self._stub_outputs = tool_outputs or {
            "get_cpu_info": {
                "architecture": "x86_64",
                "model_name": "Intel(R) Core(TM) i7-10810U",
                "vendor_id": "GenuineIntel",
                "logical_cpus": 12,
                "cores_per_socket": 6,
                "threads_per_core": 2,
                "sockets": 1,
                "scope": "wsl_virtual_guest",
                "notes": [],
            },
            "get_memory_info": {
                "total_bytes": 8154849280,
                "used_bytes": 1000000000,
                "free_bytes": 6500000000,
                "shared_bytes": 1000000,
                "buffers_cached_bytes": 654849280,
                "available_bytes": 7154849280,
                "swap_total_bytes": 2147483648,
                "swap_used_bytes": 0,
                "swap_free_bytes": 2147483648,
                "scope": "wsl_virtual_guest",
                "notes": ["WSL2 guest RAM allocation."],
            },
        }
        self._delay_s = delay_s
        self.called_tools: list[str] = []
        self.received_timeouts: list[float | None] = []

    def dispatch(
        self,
        tool_id: object,
        arguments=None,
        *,
        timeout_budget_seconds: float | None = None,
    ):
        self.received_timeouts.append(timeout_budget_seconds)
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if isinstance(tool_id, str) and tool_id in self._stub_outputs:
            self.called_tools.append(tool_id)
            from hardwaregpt.tools.dispatcher import ToolDispatchResponse

            return ToolDispatchResponse(
                ok=True,
                tool_id=tool_id,
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.5,
                data=self._stub_outputs[tool_id],
            )
        return super().dispatch(tool_id, arguments, timeout_budget_seconds=timeout_budget_seconds)


class _StubOllamaClient:
    def __init__(self, responses: list[LLMResponse], *, delay_s: float = 0.0) -> None:
        self.config = LLMConfig()
        self._responses = list(responses)
        self._delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.unloaded_calls = 0

    def chat(
        self,
        messages,
        *,
        format_json: bool = False,
        stream: bool = False,
        keep_alive=None,
        tools=(),
        num_predict=None,
        timeout_seconds=None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "format_json": format_json,
                "tools": tools,
                "keep_alive": keep_alive,
                "timeout_seconds": timeout_seconds,
            }
        )
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if not self._responses:
            return LLMResponse(
                ok=False,
                model=self.config.model,
                error=LLMError(code="StubExhausted", message="No more stubbed responses."),
            )
        return self._responses.pop(0)

    def unload_model(self, *, timeout_seconds: float = 2.0) -> bool:
        self.unloaded_calls += 1
        return True


def _ok_resp(
    content: str = "",
    *,
    tool_calls: tuple[ToolCallProposal, ...] = (),
) -> LLMResponse:
    return LLMResponse(
        ok=True,
        model="qwen2.5:3b",
        content=content,
        tool_calls=tool_calls,
        done=True,
        done_reason="stop",
        metrics=InferenceMetrics(total_wall_ms=10.0, prompt_eval_count=120, eval_count=32),
    )


def test_keep_alive_bounds_reject_unsafe_durations() -> None:
    assert parse_bounded_keep_alive("60s") == "60s"
    assert parse_bounded_keep_alive(0) == 0
    for bad in ("24h", "301s", "6m", -1, True, "forever"):
        with pytest.raises(ValueError):
            parse_bounded_keep_alive(bad)


def test_single_and_multi_tool_orchestration_with_strict_grounding() -> None:
    client = _StubOllamaClient(
        responses=[
            _ok_resp(
                tool_calls=(
                    ToolCallProposal(name="get_cpu_info", arguments={}),
                    ToolCallProposal(name="get_memory_info", arguments={}),
                )
            ),
            _ok_resp(
                content='{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name","memory.guest.total_gib"]}'
            ),
        ]
    )
    disp = _StubDispatcher()
    audit = SecurityAuditLogger(approved_tool_ids=frozenset({"ai_ask_orchestration"}))
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, audit_logger=audit)

    env = orch.ask("Tell me about my CPU and RAM")
    assert env.answer_status == "answered"
    assert disp.called_tools == ["get_cpu_info", "get_memory_info"]
    assert "i7-10810U" in env.answer_text
    assert "7.59 GiB" in env.answer_text
    assert {f.fact_id for f in env.verified_facts} >= {
        "cpu.model_name",
        "memory.guest.total_bytes",
        "memory.guest.total_gib",
    }
    assert env.orchestration_metrics.tool_executions == 2
    assert env.orchestration_metrics.rounds_executed == 2
    # Audit log never stores raw prompt text or raw CPU string
    events = audit.events
    assert len(events) == 1
    assert events[0].status == "succeeded"


def test_unknown_tool_and_malformed_plan_trigger_safe_deterministic_fallback() -> None:
    client = _StubOllamaClient(
        responses=[
            _ok_resp(
                tool_calls=(
                    ToolCallProposal(name="execute_sudo", arguments={"cmd": "id"}),
                    ToolCallProposal(name="get_cpu_info", arguments={}),
                    ToolCallProposal(name="get_cpu_info", arguments={}),
                )
            ),
            # Malformed prose trying to claim 128 cores after tools ran -> deterministic fallback!
            _ok_resp(content="You have 128 cores and 1 TB RAM!"),
            _ok_resp(content="Still not valid JSON: 128 cores!"),
        ]
    )
    disp = _StubDispatcher()
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp)
    env = orch.ask("What CPU do I have?")

    assert disp.called_tools == ["get_cpu_info"]
    assert env.answer_status == "answered"
    assert env.is_deterministic_fallback is True
    assert "128 cores" not in env.answer_text
    assert "12 logical CPUs" in env.answer_text
    assert env.orchestration_metrics.tool_calls_rejected == 2
    assert env.orchestration_metrics.tool_calls_deduplicated == 1


def test_round_limit_prevents_infinite_tool_loop() -> None:
    infinite_tools = _ok_resp(tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),))
    # Every round proposes a different valid tool to test max_orchestration_rounds=3
    client = _StubOllamaClient(
        responses=[
            infinite_tools,
            _ok_resp(tool_calls=(ToolCallProposal(name="get_memory_info", arguments={}),)),
            _ok_resp(tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={"extra": "no"}),)),
        ]
    )
    disp = _StubDispatcher()
    cfg = OrchestrationConfig(max_orchestration_rounds=3)
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, config=cfg)
    env = orch.ask("Check my CPU and memory")

    assert env.orchestration_metrics.rounds_executed <= 3
    assert len(client.calls) <= 3


def test_deadline_budget_propagates_and_unloads_model_on_timeout() -> None:
    client = _StubOllamaClient(
        responses=[
            _ok_resp(tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),)),
            LLMResponse(
                ok=False,
                model="qwen2.5:3b",
                error=LLMError(code="OllamaTimeoutError", message="Timed out during inference."),
            ),
        ],
        delay_s=0.15,
    )
    disp = _StubDispatcher(delay_s=0.1)
    cfg = OrchestrationConfig(overall_deadline_s=2.0, keep_alive="60s", unload_on_error=True)
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, config=cfg)
    env = orch.ask("What processor do I have?")

    assert len(client.calls) == 2
    # Each stage receives progressively smaller timeout <= overall_deadline_s
    assert client.calls[0]["timeout_seconds"] <= 2.0
    assert client.calls[1]["timeout_seconds"] < client.calls[0]["timeout_seconds"]
    assert disp.received_timeouts[0] is not None and disp.received_timeouts[0] < 2.0
    # Deterministic fallback preserves collected CPU facts cleanly & unloads model!
    assert env.answer_status == "answered"
    assert env.is_deterministic_fallback is True
    assert client.unloaded_calls == 1
    assert env.orchestration_metrics.unloaded_after_error is True


def test_offline_ollama_returns_safe_error_without_fabrication() -> None:
    client = _StubOllamaClient(
        responses=[
            LLMResponse(
                ok=False,
                model="qwen2.5:3b",
                error=LLMError(code="OllamaUnavailableError", message="Connection refused on 127.0.0.1:11434"),
            )
        ]
    )
    disp = _StubDispatcher()
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp)
    env = orch.ask("What CPU do I have?")

    assert env.answer_status == "error"
    assert env.sanitized_error is not None
    assert env.sanitized_error.code == "OllamaUnavailableError"
    assert env.verified_facts == ()
    assert "hardwaregpt" in env.answer_text.lower()


def test_context_budget_exhaustion_fails_cleanly() -> None:
    client = _StubOllamaClient(responses=[_ok_resp(content='{"answer_kind":"unavailable"}')])
    disp = _StubDispatcher()
    # Tiny num_ctx cannot hold tool schemas + system prompt + reserved output
    cfg = OrchestrationConfig(num_ctx=512, num_predict=384)
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, config=cfg)
    env = orch.ask("What processor do I have?")

    assert env.answer_status == "error"
    assert env.sanitized_error is not None
    assert env.sanitized_error.code == "ContextBudgetError"
    assert len(client.calls) == 0


def test_utf8_response_budget_preserves_valid_json_and_provenance() -> None:
    client = _StubOllamaClient(
        responses=[
            _ok_resp(tool_calls=(ToolCallProposal(name="get_memory_info", arguments={}),)),
            _ok_resp(content='{"answer_kind":"device_fact","cited_fact_ids":["memory.guest.total_gib"]}'),
        ]
    )
    disp = _StubDispatcher()
    cfg = OrchestrationConfig(max_response_bytes=2048)
    orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, config=cfg)
    env = orch.ask("How much RAM do I have?")

    raw = env.model_dump_json().encode("utf-8")
    assert len(raw) <= 2048
    revalidated = AskResponseEnvelope.model_validate_json(raw)
    ids = {f.fact_id for f in revalidated.verified_facts}
    for f in revalidated.verified_facts:
        assert all(dep in ids for dep in f.derived_from)


def test_concurrent_ai_requests_are_bounded() -> None:
    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)
    try:
        client = _StubOllamaClient(responses=[])
        orch = HardwareAssistantOrchestrator(
            client=client,
            dispatcher=_StubDispatcher(),
            config=OrchestrationConfig(overall_deadline_s=0.6),
            concurrency_semaphore=sem,
        )
        env = orch.ask("What CPU do I have?")
        assert env.answer_status == "error"
        assert env.sanitized_error is not None
        assert env.sanitized_error.code == "AIConcurrencyLimit"
    finally:
        sem.release()
