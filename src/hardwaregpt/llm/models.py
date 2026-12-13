"""Strict Pydantic v2 models for local Ollama requests, responses, and metrics."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

LLMRole = Literal["system", "user", "assistant", "tool"]

DEFAULT_UNTRUSTED_MODEL_NOTICE: str = (
    "All LLM-generated text, JSON, and proposed tool calls are untrusted model output. "
    "Valid JSON does not establish factual correctness, and no tool calls are executed."
)


def _check_finite_non_neg(val: object, *, field_name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be numeric.")
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval) or fval < 0:
        raise ValueError(f"{field_name} must be finite and >= 0.")
    return fval


class LLMMessage(BaseModel):
    """Role-separated chat message."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: LLMRole
    content: str = Field(max_length=65_536)
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_name: str | None = Field(default=None, max_length=128)


class ToolCallProposal(BaseModel):
    """Untrusted tool-call proposal emitted by a model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMRequest(BaseModel):
    """Validated request structure targeting local Ollama /api/generate or /api/chat."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, max_length=128)
    messages: tuple[LLMMessage, ...] = ()
    prompt: str | None = Field(default=None, max_length=65_536)
    system: str | None = Field(default=None, max_length=16_384)
    format_json: bool = False
    stream: bool = False
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    num_ctx: int = Field(default=4096, ge=512, le=32_768)
    num_predict: int = Field(default=512, ge=16, le=4096)
    seed: int | None = Field(default=42, ge=0, le=2_147_483_647)
    keep_alive: str | int = "0s"
    tools: tuple[dict[str, Any], ...] = ()
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)


class InferenceMetrics(BaseModel):
    """Timing and token counters reported by Ollama / observed by client."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_duration_ns: int | None = Field(default=None, ge=0)
    load_duration_ns: int | None = Field(default=None, ge=0)
    prompt_eval_count: int | None = Field(default=None, ge=0)
    prompt_eval_duration_ns: int | None = Field(default=None, ge=0)
    eval_count: int | None = Field(default=None, ge=0)
    eval_duration_ns: int | None = Field(default=None, ge=0)
    ttft_ms: float | None = None
    total_wall_ms: float | None = None
    tokens_per_second: float | None = None
    prompt_tokens_per_second: float | None = None

    @field_validator(
        "ttft_ms",
        "total_wall_ms",
        "tokens_per_second",
        "prompt_tokens_per_second",
        mode="before",
    )
    @classmethod
    def _validate_finite(cls, val: object, info: Any) -> float | None:
        return _check_finite_non_neg(val, field_name=info.field_name)


class ModelInformation(BaseModel):
    """Metadata for a locally installed Ollama model from /api/tags and /api/show."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    digest: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    family: str | None = None
    families: tuple[str, ...] = ()
    parameter_size: str | None = None
    quantization_level: str | None = None
    context_length: int | None = Field(default=None, ge=1)
    license: str | None = None
    capabilities: tuple[str, ...] = ()


class LLMError(BaseModel):
    """Sanitized, structured error from local Ollama client."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    message: str
    status_code: int | None = None


class LLMResponse(BaseModel):
    """Validated response envelope wrapping untrusted Ollama output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool
    model: str
    content: str = ""
    structured_json: dict[str, Any] | list[Any] | None = None
    tool_calls: tuple[ToolCallProposal, ...] = ()
    done: bool = False
    done_reason: str | None = None
    metrics: InferenceMetrics | None = None
    untrusted_notice: str = DEFAULT_UNTRUSTED_MODEL_NOTICE
    error: LLMError | None = None
