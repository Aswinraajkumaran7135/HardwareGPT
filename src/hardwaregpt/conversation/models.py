"""Strict typed models for bounded Phase 7 conversation sessions and multi-turn state."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hardwaregpt.ai.models import (
    AskResponseEnvelope,
    ExecutionRoute,
    StructuredAnswerPresentation,
    VerifiedFactCitation,
)
from hardwaregpt.models import HardwareScope
from hardwaregpt.normalization.evidence import (
    EvidenceAvailabilityStatus,
    HardwareComponentName,
    ensure_utc_timestamp,
)

ConversationTopic = Literal[
    "cpu",
    "memory",
    "memory_hardware",
    "storage",
    "gpu",
    "motherboard",
    "bios",
    "environment",
    "general_technical",
    "multi_topic",
    "ambiguous",
]

ConversationTurnStatus = Literal[
    "answered",
    "partial",
    "unavailable",
    "clarification_required",
    "refused",
    "error",
]

FreshnessKind = Literal[
    "dynamic",
    "stable",
    "unavailable",
    "historical",
    "conflicting",
]

ResolutionKind = Literal[
    "explicit",
    "pronoun_followup",
    "upgrade_followup",
    "topic_switch",
    "clarification_answer",
    "clarification_needed",
    "historical_recall",
    "general_technical",
    "refusal",
    "ambiguous",
]


class HistoricalObservationRecord(BaseModel):
    """Sanitized historical snapshot for one hardware component from an earlier turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_index: int = Field(ge=1)
    component: HardwareComponentName
    observed_at_utc: datetime
    freshness: FreshnessKind
    scope: HardwareScope
    availability_status: EvidenceAvailabilityStatus
    facts: tuple[VerifiedFactCitation, ...] = ()
    limitations: tuple[str, ...] = ()

    @field_validator("observed_at_utc")
    @classmethod
    def _validate_utc(cls, val: datetime) -> datetime:
        return ensure_utc_timestamp(val)


class PendingClarification(BaseModel):
    """Sanitized disambiguation state without retaining unsafe raw prompt prose."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidates: tuple[HardwareComponentName, ...] = Field(min_length=2, max_length=6)
    original_focus: str = Field(min_length=1, max_length=128)
    is_upgrade_question: bool = False
    created_turn: int = Field(ge=1)
    created_mono: float = Field(ge=0.0)


class ConversationTurn(BaseModel):
    """Bounded record of a completed turn stored in ephemeral session memory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_index: int = Field(ge=1)
    question_summary: str = Field(max_length=256)
    resolved_topic: ConversationTopic
    inspected_components: tuple[HardwareComponentName, ...] = ()
    answer_status: ConversationTurnStatus
    answer_summary: str = Field(max_length=320)
    fact_ids: tuple[str, ...] = Field(default=(), max_length=32)
    hardware_scopes: tuple[HardwareScope, ...] = ()
    observed_at_utc: datetime
    limitations: tuple[str, ...] = Field(default=(), max_length=8)

    @field_validator("observed_at_utc")
    @classmethod
    def _validate_utc(cls, val: datetime) -> datetime:
        return ensure_utc_timestamp(val)


class SessionStateSnapshot(BaseModel):
    """Serialized internal state container used to measure/bound session byte size."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    created_at_utc: datetime
    last_activity_utc: datetime
    session_epoch: int = Field(ge=0)
    turn_counter: int = Field(ge=0)
    active_topic: ConversationTopic | None = None
    recent_topics: tuple[ConversationTopic, ...] = ()
    last_answer_status: ConversationTurnStatus | None = None
    pending_clarification: PendingClarification | None = None
    turns: tuple[ConversationTurn, ...] = ()
    historical_by_component: dict[str, HistoricalObservationRecord] = Field(default_factory=dict)

    @field_validator("created_at_utc", "last_activity_utc")
    @classmethod
    def _validate_utc(cls, val: datetime) -> datetime:
        return ensure_utc_timestamp(val)


class ResolvedFollowUp(BaseModel):
    """Validated result of resolving a follow-up, clarification, or historical query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sanitized_question: str = Field(max_length=2048)
    resolution_kind: ResolutionKind
    resolved_topic: ConversationTopic
    target_components: tuple[HardwareComponentName, ...] = ()
    is_upgrade_question: bool = False
    is_general_tech: bool = False
    is_historical_query: bool = False
    requested_turn_index: int | None = Field(default=None, ge=1)
    clarification_candidates: tuple[HardwareComponentName, ...] = ()
    clarification_focus: str | None = Field(default=None, max_length=128)
    should_refuse: bool = False
    refusal_reason: str | None = Field(default=None, max_length=400)
    resolution_latency_ms: float = Field(default=0.0, ge=0.0)
    used_llm_resolver: bool = False


class SessionContextView(BaseModel):
    """Sanitized summary exposed by `/context` (no session ID, raw prompts, or secrets)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_count: int = Field(ge=0)
    retained_turns: int = Field(ge=0)
    active_topic: ConversationTopic | None = None
    recent_topics: tuple[ConversationTopic, ...] = ()
    last_answer_status: ConversationTurnStatus | None = None
    pending_clarification_candidates: tuple[HardwareComponentName, ...] = ()
    retained_historical_summary: tuple[str, ...] = ()
    session_serialized_bytes: int = Field(ge=0)


class ChatTurnResponse(BaseModel):
    """Structured response emitted by ConversationManager for one interactive/evaluated turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer_status: ConversationTurnStatus
    answer_text: str
    resolved_topic: ConversationTopic
    resolution_kind: ResolutionKind
    recent_topics: tuple[ConversationTopic, ...] = ()
    clarification_candidates: tuple[HardwareComponentName, ...] = ()
    verified_facts: tuple[VerifiedFactCitation, ...] = ()
    hardware_scopes: tuple[HardwareScope, ...] = ()
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_historical_response: bool = False
    historical_timestamp_utc: datetime | None = None
    ask_envelope: AskResponseEnvelope | None = None
    session_turn_index: int = Field(ge=0)
    state_committed: bool = False
    total_wall_ms: float = Field(ge=0.0)
    resolution_latency_ms: float = Field(default=0.0, ge=0.0)
    state_update_latency_ms: float = Field(default=0.0, ge=0.0)
    conversation_context_tokens: int = Field(default=0, ge=0)
    execution_route: ExecutionRoute = "llm_complex"
    presentation: StructuredAnswerPresentation | None = None

    @field_validator("historical_timestamp_utc")
    @classmethod
    def _validate_hist_utc(cls, val: datetime | None) -> datetime | None:
        return ensure_utc_timestamp(val) if val is not None else None
