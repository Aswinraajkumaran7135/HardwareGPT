"""Unit tests for Phase 8 UIConfig, launcher, service adapter, and GPU/field formatting."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.models import ChatTurnResponse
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
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.tools.dispatcher import ToolDispatchResponse
from hardwaregpt.ui import launcher
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.evidence import format_optional_int, format_optional_text, summarize_gpu_presence
from hardwaregpt.ui.services import HardwareGPTService


def _sample_snapshot() -> HardwareSnapshot:
    now = datetime.now(timezone.utc)
    return HardwareSnapshot(
        collected_at_utc=now,
        environment=EnvironmentInfo(
            hostname="private-host-01",
            kernel_release="6.6.87.2-microsoft-standard-WSL2",
            kernel_version="#1 SMP",
            architecture="x86_64",
            is_wsl=True,
            wsl_version="WSL2",
            hypervisor_vendor="Microsoft",
            virtualization_type="wsl2",
            scope="wsl_virtual_guest",
            scope_note="Running inside WSL2.",
        ),
        cpu=CpuInfo(
            architecture="x86_64",
            model_name="Intel(R) Core(TM) i7-10810U CPU @ 1.10GHz",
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
        memory_hardware=AdvancedMemoryInfo(
            status="unavailable",
            scope="wsl_virtual_guest",
            unavailable_reason="DMI SMBIOS memory tables blocked without privileges.",
            notes=["Guest cannot verify physical DIMM slots."],
        ),
        storage=StorageInfo(
            block_devices=[],
            filesystems=[],
            scope="wsl_virtual_guest",
        ),
        gpu=GpuInfo(
            status="unavailable",
            physical_gpus=[],
            virtual_or_paravirtual_adapters=[
                GpuDeviceInfo(
                    name="Direct3D /dev/dxg paravirtualized interface",
                    adapter_kind="wsl_paravirtualized_adapter",
                    is_virtual_or_paravirtual=True,
                    scope="wsl_paravirtualized",
                    source="/dev/dxg",
                )
            ],
            dxg_interface_present=True,
            notes=["Physical GPU count is unknown or unavailable from WSL2 guest."],
            scope="wsl_paravirtualized",
            sources=["/dev/dxg"],
        ),
        motherboard=MotherboardInfo(
            status="unavailable",
            scope="wsl_virtual_guest",
            unavailable_reason="Sysfs DMI board files unavailable.",
        ),
        bios=BiosInfo(
            status="unavailable",
            scope="wsl_virtual_guest",
            unavailable_reason="Sysfs DMI BIOS files unavailable.",
        ),
    )


def test_ui_config_rejects_non_loopback_and_invalid_bounds() -> None:
    cfg = UIConfig()
    assert cfg.bind_address == "127.0.0.1"
    assert cfg.port == 8501

    with pytest.raises(ValidationError):
        UIConfig(bind_address="0.0.0.0")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        UIConfig(bind_address="192.168.1.10")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        UIConfig(port=80)

    with pytest.raises(ValidationError):
        UIConfig(dynamic_stale_seconds=2.0)

    with pytest.raises(ValidationError):
        UIConfig(max_display_bytes=64000, max_dashboard_state_bytes=32000)


def test_launcher_strips_streamlit_env_and_pins_loopback_flags() -> None:
    dirty = {
        "PATH": "/usr/bin",
        "STREAMLIT_SERVER_ADDRESS": "0.0.0.0",
        "STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION": "false",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "true",
        "HOME": "/home/dell",
    }
    clean = launcher.build_clean_streamlit_env(dirty)
    assert "PATH" in clean
    assert "HOME" in clean
    assert not any(k.startswith("STREAMLIT_") for k in clean)

    cfg = UIConfig(bind_address="127.0.0.1", port=8501)
    cmd = launcher.build_streamlit_launch_command(Path("/opt/app.py"), config=cfg, python_executable="/venv/bin/python")
    assert cmd[:5] == ["/venv/bin/python", "-m", "streamlit", "run", "/opt/app.py"]
    assert "--server.address" in cmd and cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert "--server.enableXsrfProtection" in cmd and cmd[cmd.index("--server.enableXsrfProtection") + 1] == "true"
    assert "--browser.gatherUsageStats" in cmd and cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"


def test_launcher_handles_missing_streamlit_and_occupied_port_gracefully(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    app_path = launcher.resolve_app_script_path()
    assert app_path.is_file()

    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert launcher.resolve_app_script_path() == app_path
    finally:
        os.chdir(old_cwd)

    with patch("hardwaregpt.ui.launcher.is_streamlit_installed", return_value=False):
        code = launcher.launch_ui()
    assert code == 1
    assert "not installed" in capsys.readouterr().err

    with patch("hardwaregpt.ui.launcher.is_streamlit_installed", return_value=True), patch(
        "hardwaregpt.ui.launcher.check_loopback_port_available", return_value=False
    ):
        code = launcher.launch_ui(port=8501)
    assert code == 1
    assert "already in use" in capsys.readouterr().err


def test_cli_ui_flag_rejects_conflicting_flags() -> None:
    from hardwaregpt.cli import main

    with pytest.raises(SystemExit):
        main(["--ui", "--ask", "cpu"])
    with pytest.raises(SystemExit):
        main(["--ui", "--chat"])
    with pytest.raises(SystemExit):
        main(["--ui", "--json"])
    with pytest.raises(SystemExit):
        main(["--ui", "--section", "cpu"])


def test_gpu_presence_never_reports_zero_physical_gpus() -> None:
    snap = _sample_snapshot()
    report, _ = normalize_hardware_snapshot(snap)
    headline, detail = summarize_gpu_presence(report.gpu)
    assert "0 physical" not in headline.lower()
    assert "0 physical" not in detail.lower()
    assert "unverified" in headline.lower() or "no physical gpu independently verified" in headline.lower()
    assert format_optional_int(None) == "Unavailable"
    assert format_optional_text(None) == "Unavailable / Not reported"


def test_service_selective_inspection_redacts_pii_and_prunes_evidence() -> None:
    snap = _sample_snapshot()
    mock_dispatcher = MagicMock()

    def fake_dispatch(tool_id: str, arguments: dict) -> ToolDispatchResponse:
        if tool_id == "get_cpu_info":
            data = snap.cpu.model_dump(mode="json")
        elif tool_id == "get_environment_info":
            data = snap.environment.model_dump(mode="json")
        elif tool_id == "get_hardware_snapshot":
            data = snap.model_dump(mode="json")
        else:
            raise AssertionError(f"Unexpected tool call: {tool_id}")
        return ToolDispatchResponse(
            ok=True,
            tool_id=tool_id,
            status="success",
            data=data,
            duration_ms=2.0,
        )

    mock_dispatcher.dispatch.side_effect = fake_dispatch

    mock_client = MagicMock()
    svc = HardwareGPTService(
        dispatcher=mock_dispatcher,
        client=mock_client,
        llm_config=LLMConfig(),
        orch_config=OrchestrationConfig(),
        conv_config=ConversationConfig(),
    )

    bundle = svc.inspect_dashboard_section("cpu")
    assert bundle.section == "cpu"
    assert bundle.report.environment.hostname is None
    assert bundle.report.cpu.model_name == "Intel(R) Core(TM) i7-10810U CPU @ 1.10GHz"
    assert all("hostname" not in fact.attribute for fact in bundle.evidence)
    fact_ids = {f.fact_id for f in bundle.evidence}
    for fact in bundle.evidence:
        for dep in fact.derived_from:
            assert dep in fact_ids

    with pytest.raises(ValueError):
        svc.inspect_dashboard_section("arbitrary_section")


def test_service_ollama_health_caches_and_handles_offline() -> None:
    mock_dispatcher = MagicMock()
    mock_client = MagicMock()
    mock_client.check_health.return_value = (False, None, "connection refused")

    svc = HardwareGPTService(
        dispatcher=mock_dispatcher,
        client=mock_client,
        ui_config=UIConfig(ollama_status_cache_seconds=30.0),
    )
    h1 = svc.get_ollama_status(force=False)
    h2 = svc.get_ollama_status(force=False)
    assert h1.healthy is False
    assert h2.checked_at_utc == h1.checked_at_utc
    assert mock_client.check_health.call_count == 1

    mock_client.check_health.return_value = (True, "0.40.22", None)
    h3 = svc.get_ollama_status(force=True)
    assert h3.healthy is True
    assert h3.version == "0.40.22"
    assert mock_client.check_health.call_count == 2


def test_service_submission_guard_dedup_and_epoch_reset() -> None:
    mock_dispatcher = MagicMock()
    mock_client = MagicMock()
    svc = HardwareGPTService(dispatcher=mock_dispatcher, client=mock_client)

    sid = svc.create_chat_session()
    fake_turn = ChatTurnResponse(
        answer_text="Your CPU exposes 12 logical CPUs.",
        answer_status="answered",
        resolved_topic="cpu",
        resolution_kind="explicit",
        verified_facts=(),
        hardware_scopes=("wsl_virtual_guest",),
        limitations=(),
        warnings=(),
        session_turn_index=1,
        state_committed=True,
        total_wall_ms=12.0,
    )
    svc.conversation_manager.handle_turn = MagicMock(return_value=fake_turn)  # type: ignore[method-assign]

    resp1, err1, epoch1 = svc.submit_chat_turn(sid, "What CPU do I have?", submission_token="tok-1")
    assert resp1 is not None and err1 is None and epoch1 is False

    # Replay with same token is safely rejected without triggering handler again
    resp2, err2, epoch2 = svc.submit_chat_turn(sid, "What CPU do I have?", submission_token="tok-1")
    assert resp2 is None and epoch2 is False and "Duplicate" in (err2 or "")
    assert svc.conversation_manager.handle_turn.call_count == 1  # type: ignore[attr-defined]

    # Reset advances epoch cleanly without leaving stale lock
    svc.reset_chat_session(sid)
    assert svc.get_session_context_view(sid) is not None
    resp3, err3, epoch3 = svc.submit_chat_turn(sid, "What CPU do I have?", submission_token="tok-2")
    assert resp3 is not None and err3 is None and epoch3 is False

    svc.close_chat_session(sid)
