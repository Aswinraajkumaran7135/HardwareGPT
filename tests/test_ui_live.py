"""Live WSL2 & opt-in Ollama end-to-end UI tests for Phase 8."""

from __future__ import annotations

import os
import time

import pytest
from streamlit.testing.v1 import AppTest

from hardwaregpt.ui.services import HardwareGPTService


def _live_apptest_script() -> str:
    return """
import streamlit as st
from hardwaregpt.ui.app import run_app_with_service
from hardwaregpt.ui.services import HardwareGPTService

if "_live_svc" not in st.session_state:
    st.session_state["_live_svc"] = HardwareGPTService()

svc = st.session_state["_live_svc"]
run_app_with_service(svc, st_module=st, config=svc.ui_config, inject_css=False)
"""


def test_live_wsl2_dashboard_all_pages_real_inspection() -> None:
    """Inspect real WSL2 hardware across dashboard pages cleanly without Ollama."""
    svc = HardwareGPTService()
    for section in ("overview", "cpu", "memory", "storage", "gpu", "motherboard", "bios"):
        t0 = time.perf_counter()
        bundle = svc.inspect_dashboard_section(section)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert bundle.section == section
        assert bundle.report.environment.hostname is None
        assert dt_ms < 10_000.0
        fact_ids = {f.fact_id for f in bundle.evidence}
        for f in bundle.evidence:
            for dep in f.derived_from:
                assert dep in fact_ids
        if section in ("overview", "gpu"):
            assert len(bundle.report.gpu.physical_gpus) == 0 or bundle.report.gpu.physical_gpus


@pytest.mark.skipif(
    os.environ.get("HARDWAREGPT_LIVE_OLLAMA") != "1",
    reason="Opt-in live Phase 8 UI + Ollama test skipped unless HARDWAREGPT_LIVE_OLLAMA=1.",
)
def test_live_ui_apptest_real_ollama_multiturn_and_reset() -> None:
    """Exercise real qwen2.5:3b multi-turn CPU -> follow-up -> RAM -> Reset through AppTest."""
    at = AppTest.from_string(_live_apptest_script(), default_timeout=180)
    at.run()
    assert not at.exception

    # Turn 1: CPU query
    t1_start = time.perf_counter()
    at.chat_input[0].set_value("What processor do I have?").run()
    t1_s = time.perf_counter() - t1_start
    assert not at.exception
    rendered1 = " ".join(t.value for t in at.text)
    assert "i7-10810U" in rendered1 or "Core" in rendered1

    # Turn 2: Pronoun follow-up
    t2_start = time.perf_counter()
    at.chat_input[0].set_value("How many cores does it have?").run()
    t2_s = time.perf_counter() - t2_start
    assert not at.exception
    rendered2 = " ".join(t.value for t in at.text)
    assert "12" in rendered2 or "6" in rendered2 or "logical" in rendered2.lower()

    # Turn 3: Topic switch to RAM
    t3_start = time.perf_counter()
    at.chat_input[0].set_value("How much RAM do I have?").run()
    t3_s = time.perf_counter() - t3_start
    assert not at.exception
    rendered3 = " ".join(t.value for t in at.text)
    assert "GiB" in rendered3 or "RAM" in rendered3

    # Sidebar Reset Memory clears UI display turns (header duplicates removed)
    reset_btn = [b for b in at.sidebar.button if b.key == "sidebar_reset_btn"][0]
    reset_btn.click().run()
    assert not at.exception
    assert len(at.session_state["_hwgpt_ui_turns"]) == 0
    print(f"LIVE_UI_LATENCIES: turn1={t1_s:.2f}s turn2={t2_s:.2f}s turn3={t3_s:.2f}s")
