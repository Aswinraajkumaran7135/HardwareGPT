"""Strict Pydantic models for Phase 6 tool calling, grounded plans, and AI answers."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hardwaregpt.models import DispatchStatus, HardwareScope, ToolErrorDetail
from hardwaregpt.normalization.evidence import (
    EvidenceAvailabilityStatus,
    EvidenceFactKind,
    HardwareComponentName,
    ensure_utc_timestamp,
)

AI_ANSWER_SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"

AskAnswerStatus = Literal[
    "answered",
    "partial",
    "unavailable",
    "refused",
    "error",
]

GroundedAnswerKind = Literal[
    "device_fact",
    "general_technical",
    "unavailable",
    "safety_refusal",
    "ambiguous",
]

ExecutionRoute = Literal[
    "deterministic",
    "clarification",
    "llm_general",
    "llm_complex",
    "refusal",
    "error",
    "historical",
]


class ToolExecutionSummary(BaseModel):
    """Sanitized metadata for one approved tool dispatch inside an --ask request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_id: str
    status: DispatchStatus
    duration_ms: float = Field(ge=0.0)
    error_code: str | None = None
    produced_fact_ids: tuple[str, ...] = ()


class GroundedAnswerPlan(BaseModel):
    """Untrusted JSON answer plan proposed by the LLM before deterministic validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer_kind: GroundedAnswerKind
    cited_fact_ids: tuple[str, ...] = Field(default=(), max_length=32)
    general_explanation: str | None = Field(default=None, max_length=600)
    summary_note: str | None = Field(default=None, max_length=300)
    missing_reason: str | None = Field(default=None, max_length=300)
    refusal_reason: str | None = Field(default=None, max_length=300)


class VerifiedFactCitation(BaseModel):
    """Verified hardware observation/derived fact backing a device claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str
    component: HardwareComponentName
    attribute: str
    value: str | int | float | bool | None = None
    unit: str | None = None
    fact_kind: EvidenceFactKind
    derived_from: tuple[str, ...] = ()
    scope: HardwareScope
    availability_status: EvidenceAvailabilityStatus
    source: str
    observation_timestamp: datetime
    limitations: tuple[str, ...] = ()

    @field_validator("observation_timestamp")
    @classmethod
    def _validate_ts(cls, val: datetime) -> datetime:
        return ensure_utc_timestamp(val)


class OrchestrationMetrics(BaseModel):
    """Resource, budget, and timing counters for a single AI question request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rounds_executed: int = Field(ge=0)
    tool_proposals_received: int = Field(ge=0)
    tool_calls_rejected: int = Field(ge=0)
    tool_calls_deduplicated: int = Field(ge=0)
    tool_executions: int = Field(ge=0)
    total_wall_ms: float = Field(ge=0.0)
    llm_wall_ms: float = Field(ge=0.0)
    prompt_tokens_estimated_max: int = Field(default=0, ge=0)
    prompt_eval_tokens_total: int = Field(default=0, ge=0)
    eval_tokens_total: int = Field(default=0, ge=0)
    keep_alive_used: str | int = "0s"
    unloaded_after_error: bool = False
    execution_route: ExecutionRoute = "llm_complex"
    routing_ms: float = Field(default=0.0, ge=0.0)
    inspection_ms: float = Field(default=0.0, ge=0.0)


class SpecCardItem(BaseModel):
    """Single verified specification card displayed above technical details."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(max_length=80)
    value: str = Field(max_length=160)
    unit: str | None = Field(default=None, max_length=32)
    status_label: str = Field(default="Verified", max_length=48)
    scope_label: str = Field(default="", max_length=96)
    fact_id: str | None = Field(default=None, max_length=128)


class StructuredAnswerPresentation(BaseModel):
    """Schema-versioned, bounded presentation model rendered from verified facts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    presentation_version: Literal["1.0.0"] = "1.0.0"
    intro: str = Field(max_length=400)
    direct_answer: str = Field(max_length=1200)
    spec_cards: tuple[SpecCardItem, ...] = Field(default=(), max_length=8)
    spec_table_rows: tuple[dict[str, str], ...] = Field(default=(), max_length=16)
    bullets: tuple[str, ...] = Field(default=(), max_length=12)
    explanation_title: str | None = Field(default=None, max_length=96)
    explanation_text: str | None = Field(default=None, max_length=800)
    explanation_source: Literal["deterministic", "llm_general", "none"] = "none"
    technical_details: tuple[str, ...] = Field(default=(), max_length=12)
    limitations: tuple[str, ...] = Field(default=(), max_length=8)
    warnings: tuple[str, ...] = Field(default=(), max_length=8)
    follow_up_suggestions: tuple[str, ...] = Field(default=(), max_length=4)
    referenced_fact_ids: tuple[str, ...] = Field(default=(), max_length=32)


class AskResponseEnvelope(BaseModel):
    """Versioned, UTF-8 size-bounded structured output for `hardwaregpt --ask`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0.0", "1.1.0"] = AI_ANSWER_SCHEMA_VERSION
    answer_status: AskAnswerStatus
    question_sanitized: str
    answer_text: str
    verified_facts: tuple[VerifiedFactCitation, ...] = ()
    hardware_scopes: tuple[HardwareScope, ...] = ()
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    tool_executions: tuple[ToolExecutionSummary, ...] = ()
    orchestration_metrics: OrchestrationMetrics
    sanitized_error: ToolErrorDetail | None = None
    generated_at_utc: datetime
    is_deterministic_fallback: bool = False
    presentation: StructuredAnswerPresentation | None = None

    @field_validator("generated_at_utc")
    @classmethod
    def _validate_generated_at(cls, val: datetime) -> datetime:
        return ensure_utc_timestamp(val)
