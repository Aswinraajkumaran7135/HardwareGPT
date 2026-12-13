"""Tests for Phase 9B multiline sanitization, structured answer presentation, and provenance."""

from __future__ import annotations

from unittest.mock import MagicMock

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.models import AskResponseEnvelope
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.ai.presentation import humanize_scope, render_presentation_as_text
from hardwaregpt.normalization.normalizer import sanitize_hardware_string, sanitize_multiline_hardware_string
from hardwaregpt.ui.theme import sanitize_ui_text
from tests.test_phase9a_router_and_hybrid import _FastStubDispatcher


def test_multiline_sanitizer_preserves_paragraphs_without_breaking_single_line() -> None:
    raw = "Line 1: Intel i7\n\nSpecifications:\n- Reported cores: 6\n- Logical CPUs: 12\n"
    # Existing single-line attribute sanitizer keeps Phase 4 single-line behavior intact
    assert "\n" not in (sanitize_hardware_string(raw) or "")
    # Multiline sanitizer preserves paragraphs & bullets
    multi = sanitize_multiline_hardware_string(raw) or ""
    assert "\n\nSpecifications:\n- Reported cores: 6" in multi

    # UI sanitizer with preserve_newlines=True keeps structure while blocking XSS/Markdown images
    xss_multi = "<script>alert(1)</script>Paragraph 1\n\n- ![bad](https://evil.invalid/x.png) Bullet 2"
    cleaned = sanitize_ui_text(xss_multi, preserve_newlines=True)
    assert "<script" not in cleaned.lower()
    assert "evil.invalid" not in cleaned
    assert "\n\n- [image-removed: bad] Bullet 2" in cleaned


def test_structured_presentation_cpu_and_cores_focus() -> None:
    mock_client = MagicMock()
    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_FastStubDispatcher(), config=cfg)

    env_full = orch.ask("Tell me about my CPU.")
    assert env_full.schema_version == "1.1.0"
    assert env_full.presentation is not None
    pres = env_full.presentation
    assert "Linux environment running through WSL2" in pres.intro
    assert "wsl_virtual_guest" not in env_full.answer_text
    assert "\n\n" in env_full.answer_text
    assert pres.explanation_title == "What does this mean?"
    fact_ids = {f.fact_id for f in env_full.verified_facts}
    for card in pres.spec_cards:
        if card.fact_id is not None:
            assert card.fact_id in fact_ids

    # Narrow core count question should focus cards concisely without cache clutter
    env_cores = orch.ask("How many cores does my CPU have?")
    assert env_cores.presentation is not None
    card_labels = [c.label for c in env_cores.presentation.spec_cards]
    assert "Reported cores" in card_labels
    assert "Logical processors" in card_labels
    assert "L3 cache" not in card_labels


def test_structured_presentation_gpu_and_upgrade_never_zero_out_unknowns() -> None:
    mock_client = MagicMock()
    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_FastStubDispatcher(), config=cfg)

    env_gpu = orch.ask("Do I have a dedicated GPU?")
    assert env_gpu.presentation is not None
    assert "0 physical" not in env_gpu.answer_text.lower()
    assert any("Unknown / Unavailable" in c.value for c in env_gpu.presentation.spec_cards)

    env_upg = orch.ask("Can I upgrade my RAM to 32 GB?")
    assert env_upg.presentation is not None
    assert "Information unavailable" in [c.value for c in env_upg.presentation.spec_cards]
    assert "Cannot verify" in [c.value for c in env_upg.presentation.spec_cards]


def test_structured_presentation_privacy_and_utf8_budget() -> None:
    assert humanize_scope("wsl_virtual_guest") == "Linux environment running through WSL2"
    mock_client = MagicMock()
    cfg = OrchestrationConfig(
        enable_hybrid_routing=True,
        enable_structured_presentation=True,
        max_response_bytes=4096,
    )
    orch = HardwareAssistantOrchestrator(client=mock_client, dispatcher=_FastStubDispatcher(), config=cfg)
    env = orch.ask("Give me a full hardware overview.")
    raw = env.model_dump_json().encode("utf-8")
    assert len(raw) <= 4096
    revalidated = AskResponseEnvelope.model_validate_json(raw)
    assert "hidden-host" not in raw.decode("utf-8")
    if revalidated.presentation:
        text = render_presentation_as_text(revalidated.presentation)
        assert "wsl_virtual_guest" not in text
