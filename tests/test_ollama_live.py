"""Explicit opt-in live Ollama integration tests (requires HARDWAREGPT_LIVE_OLLAMA=1)."""

from __future__ import annotations

import os

import pytest

from hardwaregpt.llm.benchmark import run_benchmark_suite
from hardwaregpt.llm.client import OllamaClient

pytestmark = pytest.mark.skipif(
    os.environ.get("HARDWAREGPT_LIVE_OLLAMA") != "1",
    reason="Live Ollama tests are opt-in only (set HARDWAREGPT_LIVE_OLLAMA=1).",
)


def test_live_ollama_health_model_and_benchmark() -> None:
    client = OllamaClient()
    healthy, version, err = client.check_health()
    assert healthy is True, err
    assert version

    models = client.list_models()
    assert any(m.name.startswith("qwen2.5:3b") for m in models)

    info = client.get_model_info("qwen2.5:3b")
    assert info.context_length and info.context_length >= 4096

    report = run_benchmark_suite(client)
    assert len(report.cases) == 7
    assert any(c.ok for c in report.cases)
