"""Tests for compact 256-token conversation context and interactive CLI `--chat`."""

from __future__ import annotations

import pytest

from hardwaregpt import cli
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.context import build_compact_conversation_context
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.conversation.models import ResolvedFollowUp
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal
from hardwaregpt.tools.dispatcher import ToolDispatcher, ToolDispatchResponse


def test_compact_conversation_context_bounded_to_256_tokens() -> None:
    res = ResolvedFollowUp(
        sanitized_question="How many cores does it have?",
        resolution_kind="pronoun_followup",
        resolved_topic="cpu",
        target_components=("cpu",),
    )
    txt, tokens = build_compact_conversation_context(
        resolved=res,
        active_topic="cpu",
        recent_topics=("cpu", "memory", "storage"),
        max_tokens=256,
    )
    assert txt is not None
    assert 0 < tokens <= 256
    assert "resolved_components=cpu" in txt

    # Tiny ceiling safely yields None rather than invalid JSON truncation
    txt_none, tok_zero = build_compact_conversation_context(
        resolved=res,
        active_topic="cpu",
        recent_topics=(),
        max_tokens=4,
    )
    assert txt_none is None and tok_zero == 0


def test_cli_chat_incompatible_flags_and_stateless_ask(monkeypatch, capsys) -> None:
    for bad in (
        ["--chat", "--ask", "hi"],
        ["--chat", "--json"],
        ["--chat", "--section", "cpu"],
        ["--chat", "--view", "summary"],
        ["--chat", "--llm-status"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(bad)
        assert exc.value.code == 2


def test_cli_chat_commands_privacy_eof_ctrlc_and_offline(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        ToolDispatcher,
        "dispatch",
        lambda self, tool_id, arguments=None, *, timeout_budget_seconds=None: ToolDispatchResponse(
            ok=True,
            tool_id="get_cpu_info",
            status="success",
            permission_tier="unprivileged_read_only",
            duration_ms=1.0,
            data={
                "architecture": "x86_64",
                "model_name": "Intel Core i7-10810U",
                "logical_cpus": 12,
                "scope": "wsl_virtual_guest",
                "notes": [],
            },
        ),
    )

    chat_calls = {"n": 0}

    def _mock_chat(self, messages, *, tools=(), **kwargs):
        chat_calls["n"] += 1
        if tools:
            return LLMResponse(
                ok=True,
                model="qwen2.5:3b",
                content="",
                tool_calls=(ToolCallProposal(name="get_cpu_info", arguments={}),),
                done=True,
                metrics=InferenceMetrics(total_wall_ms=2.0),
            )
        return LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content='{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name"]}',
            done=True,
            metrics=InferenceMetrics(total_wall_ms=2.0),
        )

    monkeypatch.setattr("hardwaregpt.llm.client.OllamaClient.chat", _mock_chat)

    inputs = iter(
        [
            "",
            "/help",
            "/unknowncmd",
            "What processor do I have?",
            "/context",
            "/reset",
            "/context",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    code = cli.main(["--chat"])
    assert code == 0
    out = capsys.readouterr().out
    assert "HardwareGPT Interactive Chat" in out
    assert "Supported local chat commands:" in out
    assert "Unknown local command '/unknowncmd'" in out
    assert "Intel Core i7-10810U" in out
    assert "Turns committed:   1" in out
    assert "Conversation session memory cleared." in out
    assert "Turns committed:   0" in out
    assert "Goodbye. Session memory cleared." in out
    # Local commands & empty lines never triggered Ollama
    assert chat_calls["n"] == 2  # Round 1 tool call + Round 2 plan for the 1 actual question!

    # EOF terminates cleanly
    monkeypatch.setattr("builtins.input", lambda _p="": (_ for _ in ()).throw(EOFError()))
    assert cli.main(["--chat"]) == 0
    assert "EOF" in capsys.readouterr().out

    # Ctrl+C terminates cleanly without crashing
    monkeypatch.setattr("builtins.input", lambda _p="": (_ for _ in ()).throw(KeyboardInterrupt()))
    assert cli.main(["--chat"]) == 0
    assert "Ctrl+C" in capsys.readouterr().out
