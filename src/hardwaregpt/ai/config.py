"""Validated orchestration, resource, and keep-alive limits for Phase 6 AI execution."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

_KEEP_ALIVE_RE = re.compile(r"^(\d+)(s|m)?$")
MAX_BOUNDED_KEEP_ALIVE_SECONDS: int = 300


def parse_bounded_keep_alive(val: str | int) -> str | int:
    """Validate keep_alive as a non-negative duration capped at 300 seconds."""
    if isinstance(val, bool):
        raise ValueError("keep_alive cannot be a boolean.")
    if isinstance(val, int):
        if val < 0 or val > MAX_BOUNDED_KEEP_ALIVE_SECONDS:
            raise ValueError(f"keep_alive integer seconds must be in [0, {MAX_BOUNDED_KEEP_ALIVE_SECONDS}].")
        return val
    text = val.strip().lower()
    m = _KEEP_ALIVE_RE.match(text)
    if not m:
        raise ValueError("keep_alive must be a non-negative integer or duration ending in 's' or 'm'.")
    qty = int(m.group(1))
    unit = m.group(2) or "s"
    secs = qty * 60 if unit == "m" else qty
    if secs > MAX_BOUNDED_KEEP_ALIVE_SECONDS:
        raise ValueError(f"keep_alive cannot exceed {MAX_BOUNDED_KEEP_ALIVE_SECONDS} seconds.")
    return text


class OrchestrationConfig(BaseModel):
    """Hard-bounded configuration for AI tool calling and grounded answering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    overall_deadline_s: float = Field(default=120.0, gt=0.5, le=240.0)
    max_tool_proposals: int = Field(default=8, ge=1, le=16)
    max_tool_executions: int = Field(default=4, ge=1, le=9)
    max_orchestration_rounds: int = Field(default=3, ge=1, le=6)
    max_concurrent_ai_requests: int = Field(default=1, ge=1, le=1)
    max_user_question_bytes: int = Field(default=2048, ge=16, le=4096)
    max_tool_result_bytes: int = Field(default=16_384, ge=1024, le=32_768)
    max_response_bytes: int = Field(default=65_536, ge=2048, le=65_536)
    num_ctx: int = Field(default=4096, ge=512, le=8192)
    num_predict: int = Field(default=384, ge=64, le=1024)
    keep_alive: str | int = "60s"
    unload_on_error: bool = True
    enable_hybrid_routing: bool = False
    enable_structured_presentation: bool = False
    compact_tool_payloads: bool = True

    @field_validator("keep_alive")
    @classmethod
    def _validate_keep_alive(cls, val: str | int) -> str | int:
        return parse_bounded_keep_alive(val)
