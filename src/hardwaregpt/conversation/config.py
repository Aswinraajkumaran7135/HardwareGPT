"""Validated bounded configuration for Phase 7 ephemeral conversation memory."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ConversationConfig(BaseModel):
    """Hard-bounded in-memory session, context, and eviction limits.

    Note: Serialized UTF-8 byte limits cap stored model payloads deterministically
    and are not exact measurements of Python heap / RSS process memory.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_retained_turns: int = Field(default=8, ge=1, le=16)
    max_session_bytes: int = Field(default=32_768, ge=2048, le=65_536)
    max_llm_context_tokens: int = Field(default=256, ge=64, le=512)
    session_ttl_seconds: float = Field(default=1800.0, gt=1.0, le=7200.0)
    clarification_ttl_seconds: float = Field(default=300.0, gt=1.0, le=1800.0)
    max_active_sessions: int = Field(default=16, ge=1, le=64)
    max_total_memory_bytes: int = Field(default=524_288, ge=8192, le=1_048_576)
    session_lock_timeout_s: float = Field(default=2.0, gt=0.05, le=30.0)
    enable_llm_assisted_resolver: bool = False
