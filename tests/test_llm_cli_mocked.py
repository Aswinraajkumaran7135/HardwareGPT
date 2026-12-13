"""Mocked CLI tests for Phase 5 --llm-* commands and offline resilience."""

from __future__ import annotations

import json

import pytest

from hardwaregpt.cli import main as cli_main
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ModelInformation


def test_llm_cli_commands_with_mocked_client(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        "hardwaregpt.llm.client.OllamaClient.check_health",
        lambda self: (True, "0.40.22", None),
    )
    monkeypatch.setattr(
        "hardwaregpt.llm.client.OllamaClient.list_models",
        lambda self: [
            ModelInformation(
                name="qwen2.5:3b",
                size_bytes=1_929_000_000,
                parameter_size="3.1B",
                quantization_level="Q4_K_M",
            )
        ],
    )
    monkeypatch.setattr(
        "hardwaregpt.llm.client.OllamaClient.get_model_info",
        lambda self, name=None: ModelInformation(
            name=name or "qwen2.5:3b",
            family="qwen2",
            parameter_size="3.1B",
            quantization_level="Q4_K_M",
            context_length=32768,
            license="Qwen RESEARCH LICENSE",
            capabilities=("completion", "tools"),
        ),
    )
    monkeypatch.setattr(
        "hardwaregpt.llm.client.OllamaClient.generate",
        lambda self, *args, **kwargs: LLMResponse(
            ok=True,
            model="qwen2.5:3b",
            content="HardwareGPT is ready.",
            done=True,
            metrics=InferenceMetrics(total_wall_ms=120.0, tokens_per_second=14.5),
        ),
    )

    assert cli_main(["--llm-status"]) == 0
    assert "ONLINE" in capsys.readouterr().out

    assert cli_main(["--llm-status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["healthy"] is True

    assert cli_main(["--llm-models", "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    assert models_out[0]["name"] == "qwen2.5:3b"

    assert cli_main(["--llm-info", "--model", "qwen2.5:3b"]) == 0
    assert "32768" in capsys.readouterr().out

    assert cli_main(["--llm-test"]) == 0
    assert "HardwareGPT is ready." in capsys.readouterr().out


def test_hardware_commands_still_work_when_ollama_offline(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        "hardwaregpt.llm.client.OllamaClient.check_health",
        lambda self: (False, None, "ConnectionRefusedError"),
    )
    assert cli_main(["--llm-status"]) == 1
    assert "OFFLINE" in capsys.readouterr().out

    # Existing hardware inspection remains completely unaffected.
    assert cli_main(["--section", "cpu"]) == 0
    assert "[CPU Inspection]" in capsys.readouterr().out


def test_incompatible_llm_cli_flags_rejected() -> None:
    with pytest.raises(SystemExit) as e1:
        cli_main(["--llm-status", "--llm-models"])
    assert e1.value.code == 2

    with pytest.raises(SystemExit) as e2:
        cli_main(["--llm-status", "--section", "cpu"])
    assert e2.value.code == 2

    with pytest.raises(SystemExit) as e3:
        cli_main(["--model", "qwen2.5:3b"])
    assert e3.value.code == 2
