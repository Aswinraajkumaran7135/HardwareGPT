"""Tests for evidence freshness, dynamic changes, failed inspection, and historical recall."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

from hardwaregpt.ai.models import VerifiedFactCitation
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.freshness import (
    build_turn_qualified_citations,
    classify_fact_freshness,
)
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.tools.dispatcher import ToolDispatcher, ToolDispatchResponse


class _ChangingMemDispatcher(ToolDispatcher):
    def __init__(self) -> None:
        super().__init__(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )
        self.available_bytes = 6 * 1024**3
        self.fail_next = False

    def dispatch(self, tool_id: object, arguments=None, *, timeout_budget_seconds: float | None = None):
        if tool_id == "get_memory_info":
            if self.fail_next:
                return ToolDispatchResponse(
                    ok=False,
                    tool_id="get_memory_info",
                    status="error",
                    permission_tier="unprivileged_read_only",
                    duration_ms=1.0,
                )
            return ToolDispatchResponse(
                ok=True,
                tool_id="get_memory_info",
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data={
                    "total_bytes": 8 * 1024**3,
                    "used_bytes": 8 * 1024**3 - self.available_bytes,
                    "free_bytes": self.available_bytes,
                    "shared_bytes": 0,
                    "buffers_cached_bytes": 0,
                    "available_bytes": self.available_bytes,
                    "swap_total_bytes": 2 * 1024**3,
                    "swap_used_bytes": 0,
                    "swap_free_bytes": 2 * 1024**3,
                    "scope": "wsl_virtual_guest",
                    "notes": [],
                },
            )
        return super().dispatch(tool_id, arguments, timeout_budget_seconds=timeout_budget_seconds)


class _StubMemLLM:
    def __init__(self) -> None:
        self.config = LLMConfig()
        self.fail_offline = False

    def chat(self, messages, *, tools=(), **kwargs) -> LLMResponse:
        if self.fail_offline:
            return LLMResponse(
                ok=False,
                model="qwen2.5:3b",
                error=LLMError(code="OllamaUnavailableError", message="Offline"),
            )
        if tools:
            return LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=(ToolCallProposal(name="get_memory_info", arguments={}),),
                done=True,
                metrics=InferenceMetrics(total_wall_ms=4.0),
            )
        return LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content='{"answer_kind":"device_fact","cited_fact_ids":["memory.guest.available_gib"]}',
            done=True,
            metrics=InferenceMetrics(total_wall_ms=4.0),
        )

    def unload_model(self, *, timeout_seconds: float = 1.5) -> bool:
        return True


def test_fact_level_freshness_classification_and_cross_turn_provenance() -> None:
    ts = datetime(2026, 12, 13, 19, 0, 0, tzinfo=timezone.utc)
    dyn = VerifiedFactCitation(
        fact_id="memory.guest.available_gib",
        component="memory",
        attribute="available_gib",
        value=6.0,
        unit="GiB",
        fact_kind="derived",
        derived_from=("memory.guest.available_bytes",),
        scope="wsl_virtual_guest",
        availability_status="available",
        source="units.convert_bytes",
        observation_timestamp=ts,
    )
    parent = VerifiedFactCitation(
        fact_id="memory.guest.available_bytes",
        component="memory",
        attribute="available_bytes",
        value=6 * 1024**3,
        unit="bytes",
        fact_kind="directly_observed",
        derived_from=(),
        scope="wsl_virtual_guest",
        availability_status="available",
        source="free",
        observation_timestamp=ts,
    )
    stable = VerifiedFactCitation(
        fact_id="cpu.model_name",
        component="cpu",
        attribute="model_name",
        value="Intel Core i7-10810U",
        fact_kind="directly_observed",
        derived_from=(),
        scope="wsl_virtual_guest",
        availability_status="available",
        source="lscpu",
        observation_timestamp=ts,
    )
    assert classify_fact_freshness(dyn) == "dynamic"
    assert classify_fact_freshness(stable) == "stable"

    t1 = build_turn_qualified_citations([parent, dyn], turn_index=1)
    t2 = build_turn_qualified_citations([parent, dyn], turn_index=2)
    assert {f.fact_id for f in t1}.isdisjoint({f.fact_id for f in t2})
    assert t1[1].derived_from == ("t1.memory.guest.available_bytes",)
    assert t2[1].derived_from == ("t2.memory.guest.available_bytes",)


def test_dynamic_fresh_inspection_historical_recall_eviction_and_failed_refresh() -> None:
    disp = _ChangingMemDispatcher()
    llm = _StubMemLLM()
    orch = HardwareAssistantOrchestrator(
        client=llm,
        dispatcher=disp,
        concurrency_semaphore=threading.BoundedSemaphore(1),
    )
    mgr = ConversationManager(
        orchestrator=orch,
        config=ConversationConfig(max_retained_turns=3),
    )
    sid = mgr.start_session()

    # Turn 1: 6.00 GiB available
    r1 = mgr.handle_turn(sid, "How much RAM is available?")
    assert "6.00 GiB available" in r1.answer_text

    # Change memory state -> Turn 2: fresh inspection observes 4.00 GiB available
    time.sleep(0.02)
    disp.available_bytes = 4 * 1024**3
    r2 = mgr.handle_turn(sid, "How much of it is available?")
    assert "4.00 GiB available" in r2.answer_text

    # Historical recall explicitly labeled with Turn 2 timestamp
    rh = mgr.handle_turn(sid, "What was previously reported for my memory?")
    assert rh.is_historical_response is True
    assert rh.historical_timestamp_utc is not None
    assert "HISTORICAL OBSERVATION" in rh.answer_text
    assert "Turn 2" in rh.answer_text

    # Explicitly ask for Turn 1 after Turn 2 superseded component facts: must NOT claim Turn 2 (4.00 GiB) came from Turn 1!
    rh_t1 = mgr.handle_turn(sid, "What did you report for my RAM in turn 1?")
    assert "4.00 GiB" not in rh_t1.answer_text
    assert "Turn 1" in rh_t1.answer_text

    # Push Turn 1 out of max_retained_turns=3 window
    mgr.handle_turn(sid, "How much of it is available?")
    mgr.handle_turn(sid, "How much of it is available?")
    rh_evicted = mgr.handle_turn(sid, "What did you report in turn 1?")
    assert rh_evicted.answer_status == "unavailable"
    assert "no longer retained" in rh_evicted.answer_text.lower()

    # Failed fresh inspection (offline Ollama) MUST NOT substitute old 4.00 GiB value!
    llm.fail_offline = True
    r_fail = mgr.handle_turn(sid, "How much of it is available?")
    assert r_fail.answer_status == "error"
    assert r_fail.state_committed is False
    assert "4.00 GiB" not in r_fail.answer_text
