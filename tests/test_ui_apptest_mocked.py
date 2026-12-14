"""End-to-end Streamlit AppTest suite using mocked HardwareGPTService (zero live Ollama required)."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def _build_apptest_script(offline: bool = False, fail_second_refresh: bool = False, xss_mode: bool = False) -> str:
    return f"""
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock

import streamlit as st

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.models import AskResponseEnvelope, OrchestrationMetrics, ToolExecutionSummary
from hardwaregpt.conversation.models import ChatTurnResponse, VerifiedFactCitation
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.models import (
    AdvancedMemoryInfo,
    BiosInfo,
    CpuInfo,
    EnvironmentInfo,
    GpuDeviceInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.tools.registry import ToolAvailabilityInfo
from hardwaregpt.ui.app import run_app_with_service
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import DashboardObservationBundle, OllamaHealthSnapshot

def _get_service():
    if "_test_svc" not in st.session_state:
        now = datetime.now(timezone.utc)
        snap = HardwareSnapshot(
            collected_at_utc=now,
            environment=EnvironmentInfo(
                hostname="private-test-host",
                kernel_release="6.6.87-WSL2",
                kernel_version="#1 SMP",
                architecture="x86_64",
                is_wsl=True,
                wsl_version="WSL2",
                scope="wsl_virtual_guest",
                scope_note="WSL2 test guest.",
            ),
            cpu=CpuInfo(
                architecture="x86_64",
                model_name="<script>alert(1)</script>Intel Core i7-10810U" if {xss_mode!r} else "Intel Core i7-10810U",
                vendor_id="GenuineIntel",
                logical_cpus=12,
                cores_per_socket=6,
                threads_per_core=2,
                sockets=1,
                scope="wsl_virtual_guest",
            ),
            memory=MemoryInfo(
                total_bytes=8 * 1024**3,
                used_bytes=2 * 1024**3,
                free_bytes=5 * 1024**3,
                shared_bytes=0,
                available_bytes=6 * 1024**3,
                buffers_cached_bytes=1 * 1024**3,
                swap_total_bytes=2 * 1024**3,
                swap_used_bytes=0,
                swap_free_bytes=2 * 1024**3,
                scope="wsl_virtual_guest",
            ),
            memory_hardware=AdvancedMemoryInfo(status="unavailable", scope="wsl_virtual_guest", unavailable_reason="DMI blocked"),
            storage=StorageInfo(block_devices=[], filesystems=[], scope="wsl_virtual_guest"),
            gpu=GpuInfo(
                status="unavailable",
                physical_gpus=[],
                virtual_or_paravirtual_adapters=[
                    GpuDeviceInfo(
                        name="Direct3D /dev/dxg",
                        adapter_kind="wsl_paravirtualized_adapter",
                        is_virtual_or_paravirtual=True,
                        scope="wsl_paravirtualized",
                        source="/dev/dxg",
                    )
                ],
                dxg_interface_present=True,
                notes=["Physical GPU count is unknown or unavailable."],
                scope="wsl_paravirtualized",
                sources=["/dev/dxg"],
            ),
            motherboard=MotherboardInfo(status="unavailable", scope="wsl_virtual_guest", unavailable_reason="DMI blocked"),
            bios=BiosInfo(status="unavailable", scope="wsl_virtual_guest", unavailable_reason="DMI blocked"),
        )
        svc = MagicMock()
        svc.ui_config = UIConfig()
        svc.llm_config = LLMConfig()
        svc.orchestration_config = OrchestrationConfig()
        svc.tools_called = []
        svc.chat_calls = []
        svc._refresh_count = 0

        def _health(force=False):
            return OllamaHealthSnapshot(
                healthy=not {offline!r},
                endpoint="http://127.0.0.1:11434",
                model="qwen2.5:3b",
                version="0.40.22" if not {offline!r} else None,
                error="Connection refused" if {offline!r} else None,
                checked_at_utc=datetime.now(timezone.utc),
                checked_mono=time.monotonic(),
            )
        svc.get_ollama_status.side_effect = _health
        svc.create_chat_session.return_value = "test-session-1"
        svc.get_session_context_view.return_value = None
        svc.get_approved_tool_catalog.return_value = (
            ToolAvailabilityInfo(
                tool_id="get_cpu_info",
                description="Inspect CPU info",
                input_schema_name="NoArgsToolInput",
                output_schema_name="CpuInfo",
                required_permission="unprivileged_read_only",
                timeout_seconds=10.0,
                availability="available",
                availability_note="Available via /usr/bin/lscpu.",
            ),
        )

        def _inspect(section):
            svc._refresh_count += 1
            if {fail_second_refresh!r} and svc._refresh_count >= 2:
                raise RuntimeError("Simulated inspection timeout")
            svc.tools_called.append(section)
            comps = ("environment", "cpu", "memory", "memory_hardware", "storage", "gpu", "motherboard", "bios") if section == "overview" else (section,)
            report, ev = normalize_hardware_snapshot(snap, inspected_components=comps)
            caps = assess_capabilities(report, ev)
            return DashboardObservationBundle(
                section=section,
                report=report,
                evidence=ev,
                capabilities=caps,
                observed_at_utc=datetime.now(timezone.utc),
                observed_mono=time.monotonic(),
            )
        svc.inspect_dashboard_section.side_effect = _inspect

        def _chat(sid, question, submission_token=None):
            svc.chat_calls.append(question)
            if {offline!r}:
                return None, "Local Ollama server is offline.", False
            fact = VerifiedFactCitation(
                fact_id="cpu.model_name",
                component="cpu",
                attribute="model_name",
                value="Intel Core i7-10810U",
                unit=None,
                fact_kind="directly_observed",
                scope="wsl_virtual_guest",
                availability_status="available",
                source="lscpu",
                observation_timestamp=datetime.now(timezone.utc),
            )
            env = AskResponseEnvelope(
                answer_status="answered",
                question_sanitized=question,
                answer_text="Observed Intel Core i7-10810U exposing 12 logical CPUs inside WSL2 guest.",
                verified_facts=(fact,),
                hardware_scopes=("wsl_virtual_guest",),
                limitations=("WSL2 logical CPUs reflect guest allocation.",),
                tool_executions=(
                    ToolExecutionSummary(
                        tool_id="get_cpu_info",
                        status="success",
                        duration_ms=2.5,
                        produced_fact_ids=("cpu.model_name",),
                    ),
                ),
                orchestration_metrics=OrchestrationMetrics(
                    rounds_executed=2,
                    tool_proposals_received=1,
                    tool_calls_rejected=0,
                    tool_calls_deduplicated=0,
                    tool_executions=1,
                    total_wall_ms=15.0,
                    llm_wall_ms=12.0,
                ),
                generated_at_utc=datetime.now(timezone.utc),
                is_deterministic_fallback=False,
            )
            resp = ChatTurnResponse(
                answer_text="Observed Intel Core i7-10810U exposing 12 logical CPUs inside WSL2 guest.",
                answer_status="answered",
                resolved_topic="cpu",
                resolution_kind="explicit",
                verified_facts=(fact,),
                hardware_scopes=("wsl_virtual_guest",),
                limitations=("WSL2 logical CPUs reflect guest allocation.",),
                warnings=(),
                is_historical_response=False,
                ask_envelope=env,
                session_turn_index=1,
                state_committed=True,
                total_wall_ms=15.0,
            )
            return resp, None, False
        svc.submit_chat_turn.side_effect = _chat
        st.session_state["_test_svc"] = svc
    return st.session_state["_test_svc"]

svc = _get_service()
run_app_with_service(svc, st_module=st, config=svc.ui_config, inject_css=False)
"""


def test_apptest_navigation_never_auto_runs_tools_and_shows_not_inspected() -> None:
    at = AppTest.from_string(_build_apptest_script(), default_timeout=15)
    at.run()
    assert not at.exception
    svc = at.session_state["_test_svc"]
    assert svc.tools_called == []
    assert svc.chat_calls == []

    # Check all 10 page options exist in sidebar radio
    radio = at.sidebar.radio[0]
    assert len(radio.options) == 10
    assert "AI Assistant" in radio.options
    assert "Graphics" in radio.options

    # Navigate to Processor and verify Not Inspected state without executing tools
    radio.set_value("Processor").run()
    assert not at.exception
    assert svc.tools_called == []
    assert any("NOT INSPECTED" in m.value for m in at.info)

    # Click explicit Inspect Processor button
    inspect_btn = [b for b in at.button if b.key == "refresh_btn_cpu"][0]
    inspect_btn.click().run()
    assert not at.exception
    assert svc.tools_called == ["cpu"]
    assert any("Intel Core i7-10810U" in t.value for t in at.text)

    # Navigate to Graphics and click Inspect Graphics -> never claims "0 physical GPUs"
    at.sidebar.radio[0].set_value("Graphics").run()
    assert svc.tools_called == ["cpu"]  # no auto-run on nav
    gpu_btn = [b for b in at.button if b.key == "refresh_btn_gpu"][0]
    gpu_btn.click().run()
    assert not at.exception
    assert svc.tools_called == ["cpu", "gpu"]
    rendered_text = " ".join(t.value for t in at.text)
    assert "No physical GPU independently verified" in rendered_text
    assert "0 physical GPU" not in rendered_text


def test_apptest_failed_refresh_retains_historical_and_sanitizes_xss() -> None:
    at = AppTest.from_string(_build_apptest_script(fail_second_refresh=True, xss_mode=True), default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Processor").run()
    btn = [b for b in at.button if b.key == "refresh_btn_cpu"][0]
    btn.click().run()
    assert not at.exception
    rendered_text = " ".join(t.value for t in at.text)
    assert "<script>" not in rendered_text
    assert "Intel Core i7-10810U" in rendered_text

    # Second click triggers simulated failure -> retains previous cached bundle with HISTORICAL warning
    [b for b in at.button if b.key == "refresh_btn_cpu"][0].click().run()
    assert not at.exception
    assert any("HISTORICAL" in w.value and "Simulated inspection timeout" in w.value for w in at.warning)


def test_apptest_chat_turn_follow_up_reset_and_offline_behavior() -> None:
    at = AppTest.from_string(_build_apptest_script(offline=False), default_timeout=15)
    at.run()
    at.chat_input[0].set_value("Tell me about my CPU").run()
    assert not at.exception
    svc = at.session_state["_test_svc"]
    assert svc.chat_calls == ["Tell me about my CPU"]
    assert any("Observed Intel Core i7-10810U" in t.value for t in at.text)

    # Sidebar Reset Memory button clears conversation turns (header duplicates removed)
    reset_btn = [b for b in at.sidebar.button if b.key == "sidebar_reset_btn"][0]
    reset_btn.click().run()
    assert not at.exception
    assert svc.reset_chat_session.called

    # Offline state shows explicit offline error banner while Security and Diagnostics remains functional
    at_off = AppTest.from_string(_build_apptest_script(offline=True), default_timeout=15)
    at_off.run()
    assert any("OFFLINE" in e.value for e in at_off.error)
    at_off.sidebar.radio[0].set_value("Security and Diagnostics").run()
    assert not at_off.exception
    assert any("Approved Hardware Inspection Tool Registry" in h.value for h in at_off.subheader)
