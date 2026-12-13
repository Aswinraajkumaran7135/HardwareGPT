"""Security, XSS/Markdown sanitization, byte-bound, and multi-session isolation tests for Phase 8."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock

from hardwaregpt.models import (
    AdvancedMemoryInfo,
    BiosInfo,
    CpuInfo,
    EnvironmentInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import DashboardObservationBundle, HardwareGPTService
from hardwaregpt.ui.session_state import (
    KEY_DASHBOARD_CACHE,
    KEY_DISPLAY_TURNS,
    KEY_SESSION_HANDLE,
    UIDisplayTurn,
    append_ui_display_turn,
    compute_bundle_age_seconds,
    get_dashboard_snapshot_for_section,
    get_or_create_backend_session,
    get_session_cache_sizes,
    init_browser_state,
    reset_browser_conversation,
    store_dashboard_snapshot,
)
from hardwaregpt.ui.theme import STATIC_UI_CSS, format_status_indicator, sanitize_ui_text


def _dummy_bundle(section: str, padding_note: str = "") -> DashboardObservationBundle:
    now = datetime.now(timezone.utc)
    snap = HardwareSnapshot(
        collected_at_utc=now,
        environment=EnvironmentInfo(
            hostname="hidden-host",
            kernel_release="6.6.0-wsl2",
            kernel_version="#1",
            architecture="x86_64",
            is_wsl=True,
            wsl_version="WSL2",
            scope="wsl_virtual_guest",
            scope_note=padding_note or "WSL2 guest.",
        ),
        cpu=CpuInfo(
            architecture="x86_64",
            model_name="Intel Core i7",
            logical_cpus=8,
            scope="wsl_virtual_guest",
        ),
        memory=MemoryInfo(
            total_bytes=4 * 1024**3,
            used_bytes=1 * 1024**3,
            free_bytes=2 * 1024**3,
            shared_bytes=0,
            available_bytes=3 * 1024**3,
            buffers_cached_bytes=0,
            swap_total_bytes=0,
            swap_used_bytes=0,
            swap_free_bytes=0,
            scope="wsl_virtual_guest",
        ),
        memory_hardware=AdvancedMemoryInfo(status="unavailable", scope="wsl_virtual_guest"),
        storage=StorageInfo(block_devices=[], filesystems=[], scope="wsl_virtual_guest"),
        gpu=GpuInfo(status="unavailable", scope="wsl_paravirtualized"),
        motherboard=MotherboardInfo(status="unavailable", scope="wsl_virtual_guest"),
        bios=BiosInfo(status="unavailable", scope="wsl_virtual_guest"),
    )
    report, evidence = normalize_hardware_snapshot(snap)
    caps = assess_capabilities(report, evidence)
    return DashboardObservationBundle(
        section=section,
        report=report,
        evidence=evidence,
        capabilities=caps,
        observed_at_utc=now,
        observed_mono=time.monotonic(),
    )


def test_sanitize_ui_text_strips_html_xss_markdown_images_ansi_and_bidi() -> None:
    payload = (
        '<script>alert(1)</script>'
        '<svg onload="alert(2)">hi</svg>'
        '<img src="https://evil.invalid/x.png" onerror="alert(3)">'
        '![exfil](https://evil.invalid/track.png) '
        '[click](javascript:alert(4)) '
        '\x1b[31mRED\x1b[0m \u202eSPOOF\u202c Intel i7-10810U'
    )
    cleaned = sanitize_ui_text(payload)
    assert "<script" not in cleaned.lower()
    assert "<svg" not in cleaned.lower()
    assert "<img" not in cleaned.lower()
    assert "onerror" not in cleaned.lower()
    assert "javascript:" not in cleaned.lower()
    assert "![exfil]" not in cleaned
    assert "[image-removed: exfil]" in cleaned
    assert "evil.invalid" not in cleaned  # external markdown image target stripped completely
    assert "\x1b" not in cleaned
    assert "\u202e" not in cleaned
    assert "Intel i7-10810U" in cleaned


def test_static_css_has_zero_remote_assets_and_status_badges_are_not_color_only() -> None:
    css_lower = STATIC_UI_CSS.lower()
    assert "http://" not in css_lower
    assert "https://" not in css_lower
    assert "@import" not in css_lower
    assert "<script" not in css_lower

    for status in ("online", "offline", "available", "partial", "unavailable", "not_inspected", "stale", "historical", "failed"):
        indicator = format_status_indicator(status)
        assert "[" in indicator and "]" in indicator


def test_session_isolation_and_dashboard_cache_segregation() -> None:
    svc = HardwareGPTService(dispatcher=MagicMock(), client=MagicMock())
    state_a: dict = {}
    state_b: dict = {}
    init_browser_state(state_a)
    init_browser_state(state_b)

    sid_a = get_or_create_backend_session(state_a, service=svc)
    sid_b = get_or_create_backend_session(state_b, service=svc)
    assert sid_a != sid_b

    cfg = UIConfig()
    bundle_a = _dummy_bundle("cpu")
    store_dashboard_snapshot(state_a, bundle_a, config=cfg)

    assert get_dashboard_snapshot_for_section(state_a, "cpu") is not None
    assert get_dashboard_snapshot_for_section(state_b, "cpu") is None

    reset_browser_conversation(state_a, service=svc, new_session=True)
    assert state_a[KEY_SESSION_HANDLE] != sid_a
    assert state_b[KEY_SESSION_HANDLE] == sid_b


def test_combined_frontend_byte_bounds_enforce_chat_and_128kib_cap() -> None:
    cfg = UIConfig(
        max_display_turns=4,
        max_display_bytes=4096,
        max_dashboard_state_bytes=65536,
    )
    state: dict = {}
    init_browser_state(state)

    for i in range(10):
        turn = UIDisplayTurn(
            turn_id=f"t-{i}",
            user_text=f"Question {i}: " + ("cpu " * 60),
            answer_text=f"Answer {i}: " + ("verified " * 90),
            answer_status="answered",
            resolved_topic="cpu",
            created_at_utc=datetime.now(timezone.utc),
        )
        append_ui_display_turn(state, turn, config=cfg)

    assert len(state[KEY_DISPLAY_TURNS]) <= cfg.max_display_turns
    sizes = get_session_cache_sizes(state)
    assert sizes["chat_bytes"] <= cfg.max_display_bytes
    assert sizes["total_bytes"] <= cfg.max_dashboard_state_bytes

    # Push multiple large dashboard sections; older sections should be evicted cleanly
    for sec in ("cpu", "memory", "storage", "gpu", "motherboard", "bios", "overview"):
        store_dashboard_snapshot(state, _dummy_bundle(sec), config=cfg)

    sizes_after = get_session_cache_sizes(state)
    assert sizes_after["total_bytes"] <= cfg.max_dashboard_state_bytes
    assert "overview" in state[KEY_DASHBOARD_CACHE]
    # Verify serialized dashboard + turns remain valid JSON
    serialized = json.dumps(
        {
            "turns": [t.model_dump(mode="json") for t in state[KEY_DISPLAY_TURNS]],
            "cache": {k: v.model_dump(mode="json") for k, v in state[KEY_DASHBOARD_CACHE].items()},
        }
    )
    assert len(serialized.encode("utf-8")) <= cfg.max_dashboard_state_bytes


def test_bundle_age_computation_tracks_stale_threshold() -> None:
    bundle = _dummy_bundle("cpu")
    stale_bundle = bundle.model_copy(update={"observed_mono": time.monotonic() - 75.0})
    assert compute_bundle_age_seconds(stale_bundle) >= 75.0
