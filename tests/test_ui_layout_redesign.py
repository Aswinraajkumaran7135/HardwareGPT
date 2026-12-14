"""Regression tests for ChatGPT-style layout redesign, sidebar structure, and dashboard AttributeError fixes."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from hardwaregpt.ui.theme import STATIC_UI_CSS


def test_css_defines_persistent_header_scrollable_chat_and_wrapping() -> None:
    assert ".st-key-hwgpt_chat_header" in STATIC_UI_CSS
    assert ".st-key-hwgpt_chat_scroll" in STATIC_UI_CSS
    assert "overflow-y: auto" in STATIC_UI_CSS
    assert "overflow-wrap: anywhere" in STATIC_UI_CSS
    assert "label:has(input:checked)" in STATIC_UI_CSS
    low = STATIC_UI_CSS.lower()
    assert "http://" not in low
    assert "https://" not in low
    assert "<script" not in low


def test_config_toml_supports_dual_dark_and_light_themes() -> None:
    cfg = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    content = cfg.read_text(encoding="utf-8")
    assert "[theme.dark]" in content
    assert "[theme.light]" in content
    assert 'primaryColor = "#3B82F6"' in content


def test_no_duplicate_header_buttons_and_six_turn_human_labels() -> None:
    from tests.test_phase9c_ui_ux import _real_offline_hybrid_apptest_script

    at = AppTest.from_string(_real_offline_hybrid_apptest_script(), default_timeout=25)
    at.run()
    assert not at.exception

    # Sidebar must contain New Chat, Reset Memory, and Ollama Refresh right at the top
    sb_keys = [b.key for b in at.sidebar.button]
    assert "sidebar_new_chat_btn" in sb_keys
    assert "sidebar_reset_btn" in sb_keys
    assert "sidebar_check_ollama_btn" in sb_keys

    # Submit CPU question + 5 follow-up questions (6 turns total)
    prompts = [
        "Tell me about my CPU",
        "How many cores does it have?",
        "What is its L3 cache?",
        "How much RAM do I have?",
        "What storage devices are mounted?",
        "Why are motherboard and BIOS details unavailable?",
    ]
    for q in prompts:
        at.chat_input[0].set_value(q).run()
        assert not at.exception

    # Duplicate conversation buttons must NEVER appear in main header
    main_keys = [b.key for b in at.button]
    assert "chat_new_btn" not in main_keys
    assert "chat_reset_btn" not in main_keys
    assert [k for k in main_keys if k and k.startswith("suggested_q_")] == []

    # Human-friendly status caption used instead of raw bracketed badges in message headers
    captions_joined = "\n".join(c.value for c in at.caption)
    assert "Verified answer" in captions_joined or "Partial verification" in captions_joined
    assert "[ANSWERED]" not in captions_joined
    assert "Deterministic Fast Path (0 LLM calls)" not in captions_joined

    # Technical telemetry moved cleanly into Response Diagnostics expander
    assert len(at.session_state["_hwgpt_ui_turns"]) == 6
    all_text = "\n".join(t.value for t in at.text)
    assert "Turn: 1" in all_text
    assert "Turn: 5" in all_text or "Turn: 6" in all_text
    assert "Execution route:" in all_text

    # Clicking sidebar New Chat restores the 6 welcome cards cleanly
    new_btn = [b for b in at.sidebar.button if b.key == "sidebar_new_chat_btn"][0]
    new_btn.click().run()
    assert not at.exception
    assert len(at.session_state["_hwgpt_ui_turns"]) == 0
    assert len([b for b in at.button if b.key and b.key.startswith("suggested_q_")]) == 6


def test_all_dashboard_pages_handle_dimm_utilization_and_raw_bytes_without_attribute_error() -> None:
    script = """
from datetime import datetime, timezone
from unittest.mock import MagicMock
import streamlit as st
from hardwaregpt.models import (
    AdvancedMemoryInfo, BiosInfo, BlockDeviceInfo, CpuInfo, EnvironmentInfo, FilesystemMountInfo,
    GpuInfo, HardwareSnapshot, MemoryInfo, MemoryModuleInfo, MotherboardInfo, StorageInfo,
)
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.ui.app import run_app_with_service
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import DashboardObservationBundle

if "_dash_svc" not in st.session_state:
    now = datetime.now(timezone.utc)
    snap = HardwareSnapshot(
        collected_at_utc=now,
        environment=EnvironmentInfo(
            hostname="host-mask",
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
            model_name="Intel(R) Core(TM) i7-10810U CPU @ 1.10GHz",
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
            buffers_cached_bytes=1 * 1024**3,
            available_bytes=6 * 1024**3,
            swap_total_bytes=2 * 1024**3,
            swap_used_bytes=0,
            swap_free_bytes=2 * 1024**3,
            scope="wsl_virtual_guest",
        ),
        memory_hardware=AdvancedMemoryInfo(
            status="available",
            slots_total=2,
            slots_populated=1,
            max_capacity_bytes=32 * 1024**3,
            modules=[
                MemoryModuleInfo(
                    slot="DIMM_A",
                    size_bytes=16 * 1024**3,
                    memory_type="DDR4",
                    speed_mts=3200,
                    manufacturer="TestDRAM",
                )
            ],
            scope="native_linux_host",
        ),
        storage=StorageInfo(
            block_devices=[
                BlockDeviceInfo(name="sda", size_bytes=256 * 1024**3, device_type="disk", is_virtual_disk=True)
            ],
            filesystems=[
                FilesystemMountInfo(
                    source="/dev/sda",
                    target="/",
                    size_bytes=256 * 1024**3,
                    used_bytes=32 * 1024**3,
                    available_bytes=224 * 1024**3,
                    capacity_percent="12%",
                    classification="wsl_virtual_root",
                )
            ],
            scope="wsl_virtual_guest",
        ),
        gpu=GpuInfo(status="unavailable", scope="wsl_paravirtualized", dxg_interface_present=True),
        motherboard=MotherboardInfo(status="unavailable", scope="wsl_virtual_guest", unavailable_reason="DMI blocked"),
        bios=BiosInfo(status="unavailable", scope="wsl_virtual_guest", unavailable_reason="DMI blocked"),
    )
    svc = MagicMock()
    svc.ui_config = UIConfig()
    svc.llm_config = MagicMock(model="qwen2.5:3b", num_ctx=4096, num_predict=384)
    svc.orchestration_config = MagicMock(overall_deadline_s=120.0, max_concurrent_ai_requests=1)
    svc.get_ollama_status.return_value = MagicMock(
        healthy=True, endpoint="http://127.0.0.1:11434", model="qwen2.5:3b",
        version="0.40.22", error=None, checked_at_utc=now, checked_mono=0.0, verified=True, model_available=True,
    )
    svc.get_session_context_view.return_value = None
    svc.get_approved_tool_catalog.return_value = ()
    def _inspect(section):
        comps = ("environment","cpu","memory","memory_hardware","storage","gpu","motherboard","bios") if section=="overview" else (("memory","memory_hardware") if section=="memory" else (section,))
        rep, ev = normalize_hardware_snapshot(snap, inspected_components=comps)
        return DashboardObservationBundle(section=section, report=rep, evidence=ev, capabilities=assess_capabilities(rep, ev), observed_at_utc=now, observed_mono=0.0)
    svc.inspect_dashboard_section.side_effect = _inspect
    st.session_state["_dash_svc"] = svc

run_app_with_service(st.session_state["_dash_svc"], st_module=st, inject_css=False)
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception

    for page, btn_key in (
        ("System Overview", "refresh_btn_overview"),
        ("Processor", "refresh_btn_cpu"),
        ("Memory", "refresh_btn_memory"),
        ("Storage", "refresh_btn_storage"),
        ("Graphics", "refresh_btn_gpu"),
        ("Motherboard", "refresh_btn_motherboard"),
        ("BIOS and Firmware", "refresh_btn_bios"),
    ):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
        btn = [b for b in at.button if b.key == btn_key][0]
        btn.click().run()
        assert not at.exception, f"Page {page} raised: {at.exception}"

    # Memory page must format raw_bytes + utilization % + 3200 MT/s DIMM cleanly
    at.sidebar.radio[0].set_value("Memory").run()
    mem_text = "\n".join(t.value for t in at.text)
    assert "8.00 GiB" in mem_text
    assert "25.0%" in mem_text
