"""Session lifecycle, bounds, isolation, concurrency, reset/close/expiration tests (Phase 7)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.conversation.session import (
    ConversationSessionStore,
    SessionCapacityError,
    SessionNotFoundError,
)
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import InferenceMetrics, LLMResponse, ToolCallProposal
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.tools.dispatcher import ToolDispatcher, ToolDispatchResponse


class _FastStubDispatcher(ToolDispatcher):
    def __init__(self) -> None:
        super().__init__(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )
        self.cpu_model = "Intel Core i7-10810U"
        self.mem_avail = 7000 * 1024**2

    def dispatch(self, tool_id: object, arguments=None, *, timeout_budget_seconds: float | None = None):
        if tool_id == "get_cpu_info":
            return ToolDispatchResponse(
                ok=True,
                tool_id="get_cpu_info",
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data={
                    "architecture": "x86_64",
                    "model_name": self.cpu_model,
                    "logical_cpus": 12,
                    "cores_per_socket": 6,
                    "threads_per_core": 2,
                    "sockets": 1,
                    "scope": "wsl_virtual_guest",
                    "notes": [],
                },
            )
        if tool_id == "get_memory_info":
            return ToolDispatchResponse(
                ok=True,
                tool_id="get_memory_info",
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data={
                    "total_bytes": 8 * 1024**3,
                    "used_bytes": 8 * 1024**3 - self.mem_avail,
                    "free_bytes": self.mem_avail,
                    "shared_bytes": 0,
                    "buffers_cached_bytes": 0,
                    "available_bytes": self.mem_avail,
                    "swap_total_bytes": 2 * 1024**3,
                    "swap_used_bytes": 0,
                    "swap_free_bytes": 2 * 1024**3,
                    "scope": "wsl_virtual_guest",
                    "notes": [],
                },
            )
        return super().dispatch(tool_id, arguments, timeout_budget_seconds=timeout_budget_seconds)


class _ScriptedLLMClient:
    def __init__(self, *, delay_s: float = 0.0) -> None:
        self.config = LLMConfig()
        self._delay_s = delay_s
        self.sem = threading.BoundedSemaphore(1)

    def chat(self, messages, *, tools=(), **kwargs) -> LLMResponse:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        msg_text = " ".join(m.content for m in messages).lower()
        if tools:
            if "memory" in msg_text or "ram" in msg_text:
                tc = (ToolCallProposal(name="get_memory_info", arguments={}),)
            else:
                tc = (ToolCallProposal(name="get_cpu_info", arguments={}),)
            return LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=tc,
                done=True,
                metrics=InferenceMetrics(total_wall_ms=5.0),
            )
        if "memory.guest" in msg_text:
            plan = '{"answer_kind":"device_fact","cited_fact_ids":["memory.guest.total_gib","memory.guest.available_gib"]}'
        else:
            plan = '{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name","cpu.cores_per_socket"]}'
        return LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content=plan,
            done=True,
            metrics=InferenceMetrics(total_wall_ms=5.0),
        )

    def unload_model(self, *, timeout_seconds: float = 1.5) -> bool:
        return True


def _make_manager(
    *,
    conv_cfg: ConversationConfig | None = None,
    orch_cfg: OrchestrationConfig | None = None,
    delay_s: float = 0.0,
) -> ConversationManager:
    client = _ScriptedLLMClient(delay_s=delay_s)
    disp = _FastStubDispatcher()
    sem = threading.BoundedSemaphore(1)
    orch = HardwareAssistantOrchestrator(
        client=client,
        dispatcher=disp,
        config=orch_cfg or OrchestrationConfig(),
        concurrency_semaphore=sem,
    )
    return ConversationManager(
        orchestrator=orch,
        config=conv_cfg or ConversationConfig(),
        orchestration_config=orch_cfg or OrchestrationConfig(),
    )


def test_session_isolation_eviction_capacity_and_privacy_in_context() -> None:
    cfg = ConversationConfig(max_active_sessions=3, max_retained_turns=3, max_session_bytes=8192)
    mgr = _make_manager(conv_cfg=cfg)
    s1 = mgr.start_session()
    s2 = mgr.start_session()

    mgr.handle_turn(s1, "What processor do I have?")
    mgr.handle_turn(s2, "How much RAM do I have?")

    ctx1 = mgr.get_context_view(s1)
    ctx2 = mgr.get_context_view(s2)
    assert ctx1.active_topic == "cpu"
    assert ctx2.active_topic == "memory"
    # Session identifiers never leak through /context
    ctx1_json = ctx1.model_dump_json()
    assert s1 not in ctx1_json
    assert "question_summary" not in ctx1_json

    # Turn bound (max_retained_turns=3) evicts oldest deterministically
    for _ in range(5):
        mgr.handle_turn(s1, "How many cores does it have?")
    ctx1_after = mgr.get_context_view(s1)
    assert ctx1_after.turn_count == 6
    assert ctx1_after.retained_turns == 3

    # Active session capacity bound evicts oldest idle (s2 or s1), never exceeding limit
    s3 = mgr.start_session()
    s4 = mgr.start_session()
    assert mgr.store.active_session_count() <= 3
    mgr.end_session(s3)
    mgr.end_session(s4)
    # Closed session cannot be resurrected
    with pytest.raises(SessionNotFoundError):
        mgr.get_context_view(s4)


def test_active_sessions_are_not_evicted_when_all_slots_in_flight() -> None:
    store = ConversationSessionStore(ConversationConfig(max_active_sessions=1))
    s1 = store.create_session()
    sess, _st, _ep = store.begin_turn_reservation(s1)
    try:
        with pytest.raises(SessionCapacityError):
            store.create_session()
    finally:
        store.end_turn_reservation(sess)


def test_total_memory_budget_evicts_idle_sessions() -> None:
    # Minimal 8192-byte global budget across sessions
    cfg = ConversationConfig(max_active_sessions=10, max_total_memory_bytes=8192, max_session_bytes=4096)
    mgr = _make_manager(conv_cfg=cfg)
    ids = [mgr.start_session() for _ in range(8)]
    for sid in ids:
        try:
            mgr.handle_turn(sid, "What CPU do I have?")
        except Exception:
            pass
    assert mgr.store.total_serialized_bytes() <= cfg.max_total_memory_bytes


def test_concurrent_turns_same_session_serialize_and_reset_invalidates_inflight() -> None:
    mgr = _make_manager(delay_s=0.12)
    s1 = mgr.start_session()

    results: list[Any] = []

    def _run_q(q: str) -> None:
        results.append(mgr.handle_turn(s1, q))

    t1 = threading.Thread(target=_run_q, args=("What processor do I have?",))
    t2 = threading.Thread(target=_run_q, args=("How much RAM do I have?",))
    t1.start()
    time.sleep(0.02)
    t2.start()
    t1.join()
    t2.join()

    assert len(results) == 2
    assert all(r.answer_status in ("answered", "partial") for r in results)
    # Turn counters are strictly sequential without race clobbering
    assert sorted(r.session_turn_index for r in results) == [1, 2]

    # Test reset DURING an in-flight turn invalidates its commit!
    slow_mgr = _make_manager(delay_s=0.25)
    s_reset = slow_mgr.start_session()
    out_box: list[Any] = []

    def _inflight() -> None:
        out_box.append(slow_mgr.handle_turn(s_reset, "What processor do I have?"))

    t_in = threading.Thread(target=_inflight)
    t_in.start()
    time.sleep(0.05)
    slow_mgr.reset_session(s_reset)  # Bumps epoch mid-flight!
    t_in.join()

    assert len(out_box) == 1
    assert out_box[0].state_committed is False
    assert slow_mgr.get_context_view(s_reset).turn_count == 0
    assert slow_mgr.get_context_view(s_reset).active_topic is None

    # Test close DURING an in-flight turn prevents state resurrection
    close_mgr = _make_manager(delay_s=0.25)
    s_close = close_mgr.start_session()
    close_box: list[Any] = []
    t_cl = threading.Thread(target=lambda: close_box.append(close_mgr.handle_turn(s_close, "What processor do I have?")))
    t_cl.start()
    time.sleep(0.05)
    close_mgr.end_session(s_close)
    t_cl.join()

    assert close_box[0].state_committed is False
    with pytest.raises(SessionNotFoundError):
        close_mgr.get_context_view(s_close)


def test_expired_and_timed_out_turns_do_not_commit() -> None:
    # Tiny TTL expires session
    exp_mgr = _make_manager(conv_cfg=ConversationConfig(session_ttl_seconds=1.1))
    s_exp = exp_mgr.start_session()
    time.sleep(1.15)
    resp = exp_mgr.handle_turn(s_exp, "What CPU do I have?")
    assert resp.answer_status == "error"

    # Deadline exceeded mid-request prevents state commit
    to_mgr = _make_manager(orch_cfg=OrchestrationConfig(overall_deadline_s=0.6), delay_s=0.45)
    s_to = to_mgr.start_session()
    to_resp = to_mgr.handle_turn(s_to, "What CPU do I have?")
    assert to_resp.state_committed is False
    assert to_mgr.get_context_view(s_to).turn_count == 0
