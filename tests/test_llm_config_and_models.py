"""Phase 5 tests for LLMConfig, local endpoint restrictions, and strict LLM models."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from hardwaregpt.llm.config import (
    LLMConfig,
    validate_local_ollama_endpoint,
)
from hardwaregpt.llm.models import (
    InferenceMetrics,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ModelInformation,
)


def test_default_llm_config_matches_phase5_benchmark_settings() -> None:
    cfg = LLMConfig()
    assert cfg.model == "qwen2.5:3b"
    assert cfg.endpoint == "http://127.0.0.1:11434"
    assert cfg.temperature == 0.1
    assert cfg.num_ctx == 4096
    assert cfg.num_predict == 512
    assert cfg.connect_timeout_s == 5.0
    assert cfg.generation_timeout_s == 120.0
    assert cfg.max_request_bytes == 32_768
    assert cfg.max_response_bytes == 131_072
    assert cfg.max_concurrent_requests == 1
    assert cfg.seed == 42


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "",
        "https://api.openai.com",
        "http://localhost:11434",  # DNS localhost rejected in favor of literal 127.0.0.1
        "http://0.0.0.0:11434",
        "http://192.168.1.10:11434",
        "http://127.0.0.1:8080",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:11434/api",
        "http://127.0.0.1:11434?x=1",
        "http://127.0.0.1:11434#frag",
        "https://127.0.0.1:11434",
    ],
)
def test_endpoint_validation_rejects_remote_dns_credentials_and_bad_ports(
    bad_endpoint: str,
) -> None:
    with pytest.raises(ValueError):
        validate_local_ollama_endpoint(bad_endpoint)
    with pytest.raises(ValidationError):
        LLMConfig(endpoint=bad_endpoint)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": True},
        {"temperature": 1.5},
        {"num_ctx": True},
        {"num_ctx": 256},
        {"num_predict": 4096, "num_ctx": 4096},
        {"connect_timeout_s": float("nan")},
        {"generation_timeout_s": 0.1},
        {"max_concurrent_requests": 4},
        {"seed": True},
        {"keep_alive": True},
        {"keep_alive": 10},
        {"model": "evil; rm -rf /"},
        {"unexpected_override": True},
    ],
)
def test_llm_config_rejects_non_finite_bool_and_unexpected_fields(
    bad_kwargs: dict[str, object],
) -> None:
    with pytest.raises((ValidationError, ValueError)):
        LLMConfig(**bad_kwargs)  # type: ignore[arg-type]


def test_llm_models_reject_unexpected_fields_and_non_finite_metrics() -> None:
    with pytest.raises(ValidationError):
        InferenceMetrics(tokens_per_second=float("nan"))
    with pytest.raises(ValidationError):
        InferenceMetrics(ttft_ms=math.inf)
    with pytest.raises(ValidationError):
        InferenceMetrics(total_wall_ms=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        LLMMessage(role="system", content="hi", extra_field="bad")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        LLMRequest(model="qwen2.5:3b", extra="bad")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ModelInformation(name="qwen2.5:3b", extra="bad")  # type: ignore[call-arg]

    resp = LLMResponse(ok=True, model="qwen2.5:3b", content="hello", done=True)
    assert "untrusted" in resp.untrusted_notice.lower()
