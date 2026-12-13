"""CLI integration tests for `hardwaregpt --ask` (mocked Ollama + offline resilience)."""

from __future__ import annotations

import json

import pytest

from hardwaregpt import cli
from hardwaregpt.ai.models import AskResponseEnvelope
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal


def test_cli_ask_incompatible_flag_combinations_rejected() -> None:
    for bad_argv in (
        ["--ask", "hi", "--llm-status"],
        ["--ask", "hi", "--view", "summary"],
        ["--ask", "hi", "--section", "cpu"],
        ["--ask", "hi", "--list-tools"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(bad_argv)
        assert exc.value.code == 2


def test_cli_ask_json_and_text_modes(monkeypatch, capsys) -> None:
    responses = [
        LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content="",
            tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),),
            done=True,
            done_reason="stop",
            metrics=InferenceMetrics(total_wall_ms=10.0),
        ),
        LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content='{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name"]}',
            done=True,
            done_reason="stop",
            metrics=InferenceMetrics(total_wall_ms=12.0),
        ),
    ]

    def _fake_chat(self, messages, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr("hardwaregpt.llm.client.OllamaClient.chat", _fake_chat)

    code = cli.main(["--ask", "What processor do I have?", "--json"])
    assert code == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    env = AskResponseEnvelope.model_validate(parsed)
    assert env.schema_version == "1.0.0"
    assert env.answer_status in ("answered", "partial")
    assert env.tool_executions[0].tool_id == "get_cpu_info"

    # Now test human-readable text output
    responses.extend(
        [
            LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),),
                done=True,
            ),
            LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content='{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name"]}',
                done=True,
            ),
        ]
    )
    code_txt = cli.main(["--ask", "What processor do I have?"])
    assert code_txt == 0
    txt_out = capsys.readouterr().out
    assert "HardwareGPT Answer [" in txt_out
    assert "Verified Evidence (" in txt_out


def test_cli_ask_offline_and_timeout_handling(monkeypatch, capsys) -> None:
    def _offline_chat(self, messages, **kwargs):
        return LLMResponse(
            ok=False,
            model="qwen2.5:3b",
            error=LLMError(code="OllamaUnavailableError", message="Ollama unreachable."),
        )

    monkeypatch.setattr("hardwaregpt.llm.client.OllamaClient.chat", _offline_chat)
    code = cli.main(["--ask", "How much RAM is available?", "--json"])
    assert code == 1
    out = capsys.readouterr().out
    env = AskResponseEnvelope.model_validate_json(out)
    assert env.answer_status == "error"
    assert env.sanitized_error is not None
    assert env.sanitized_error.code == "OllamaUnavailableError"

    # Existing deterministic inspection still works completely when Ollama is offline!
    det_code = cli.main(["--section", "cpu"])
    assert det_code == 0
    det_out = capsys.readouterr().out
    assert "Processor" in det_out or "CPU" in det_out
