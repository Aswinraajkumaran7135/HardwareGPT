"""Tests for Phase 9C UI/UX refinements: branding, welcome transition, offline Q&A, & guards."""

from __future__ import annotations

from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ui.assets import HARDWAREGPT_FAVICON_DATA_URI, HARDWAREGPT_LOGO_SVG
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.theme import STATIC_UI_CSS, get_package_version
from tests.test_phase9a_router_and_hybrid import _FastStubDispatcher


def test_assets_and_css_contain_zero_external_urls_and_hide_deploy() -> None:
    for content in (HARDWAREGPT_LOGO_SVG, HARDWAREGPT_FAVICON_DATA_URI, STATIC_UI_CSS):
        low = content.lower().replace("http://www.w3.org/2000/svg", "").replace("http%3a//www.w3.org/2000/svg", "")
        assert "http://" not in low
        assert "https://" not in low
        assert "<script" not in low
    assert "stAppDeployButton" in STATIC_UI_CSS
    assert get_package_version()


def _real_offline_hybrid_apptest_script(pending_only_probe: bool = False) -> str:
    return f"""
from unittest.mock import MagicMock
import streamlit as st

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.llm.models import LLMError, LLMResponse
from hardwaregpt.ui.app import run_app_with_service
from hardwaregpt.ui.services import HardwareGPTService
from tests.test_phase9a_router_and_hybrid import _FastStubDispatcher

if "_p9_svc" not in st.session_state:
    mock_client = MagicMock()
    mock_client.config = MagicMock(endpoint="http://127.0.0.1:11434", model="qwen2.5:3b", num_ctx=4096, num_predict=384, max_request_bytes=32768)
    mock_client.check_health.return_value = (False, None, "Ollama offline")
    mock_client.chat.return_value = LLMResponse(
        ok=False, model="qwen2.5:3b", error=LLMError(code="OllamaUnavailableError", message="Offline")
    )
    disp = _FastStubDispatcher()
    svc = HardwareGPTService(
        dispatcher=disp,
        client=mock_client,
        orch_config=OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True),
    )
    st.session_state["_p9_svc"] = svc

run_app_with_service(st.session_state["_p9_svc"], st_module=st, inject_css=False)
"""


def test_welcome_screen_transitions_and_offline_deterministic_chat_works() -> None:
    at = AppTest.from_string(_real_offline_hybrid_apptest_script(), default_timeout=20)
    at.run()
    assert not at.exception

    # Welcome screen shows 6 suggested cards initially, zero active turns
    suggested = [b for b in at.button if b.key and b.key.startswith("suggested_q_")]
    assert len(suggested) == 6
    assert any("OFFLINE" in e.value for e in at.error)

    # Clicking a suggested card executes offline deterministic inspection (0 Ollama calls!)
    suggested[0].click().run()
    assert not at.exception

    # Suggested welcome cards are hidden once in conversation mode!
    assert [b for b in at.button if b.key and b.key.startswith("suggested_q_")] == []
    rendered_text = "\n".join(t.value for t in at.text)
    assert "Intel(R) Core(TM) i7-10810U" in rendered_text
    assert "wsl_virtual_guest" not in rendered_text

    # Follow-up suggestion button works cleanly without bringing back welcome screen
    followups = [b for b in at.button if b.key and b.key.startswith("followup_")]
    assert len(followups) >= 1
    followups[0].click().run()
    assert not at.exception
    assert len(at.session_state["_hwgpt_ui_turns"]) == 2
    assert [b for b in at.button if b.key and b.key.startswith("suggested_q_")] == []

    # Sidebar New Chat restores welcome screen & suggested cards cleanly
    new_btn = [b for b in at.sidebar.button if b.key == "sidebar_new_chat_btn"][0]
    new_btn.click().run()
    assert not at.exception
    assert len(at.session_state["_hwgpt_ui_turns"]) == 0
    assert len([b for b in at.button if b.key and b.key.startswith("suggested_q_")]) == 6


def test_ollama_model_unavailable_and_unverified_states() -> None:
    mock_disp = MagicMock()
    mock_client = MagicMock()
    mock_client.check_health.return_value = (True, "0.40.22", None)
    mock_client.list_models.return_value = []  # qwen2.5:3b missing!

    svc = HardwareGPTService(dispatcher=mock_disp, client=mock_client)
    unverified = svc.peek_ollama_status()
    assert unverified.verified is False

    checked = svc.get_ollama_status(force=True)
    assert checked.verified is True
    assert checked.healthy is True
    assert checked.model_available is False
