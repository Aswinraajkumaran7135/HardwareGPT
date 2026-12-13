"""Evidence and provenance models for HardwareGPT Phase 4."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hardwaregpt.models import HardwareScope

EvidenceAvailabilityStatus = Literal[
    "available",
    "partial",
    "unavailable",
    "unknown",
    "not_inspected",
    "not_applicable",
]

EvidenceFactKind = Literal[
    "directly_observed",
    "derived",
    "unknown",
    "unavailable",
    "conflicting",
]

HardwareComponentName = Literal[
    "environment",
    "cpu",
    "memory",
    "memory_hardware",
    "storage",
    "gpu",
    "motherboard",
    "bios",
]

_FACT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")


def ensure_utc_timestamp(dt: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and normalized to UTC."""
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise ValueError("Timestamps must be timezone-aware UTC (offset 00:00).")
    return dt.astimezone(timezone.utc)


class EvidenceFact(BaseModel):
    """Immutable normalized hardware evidence item with strict provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str = Field(min_length=1, max_length=128)
    component: HardwareComponentName
    attribute: str = Field(min_length=1, max_length=128)
    value: str | int | float | bool | None = None
    unit: str | None = Field(default=None, max_length=32)
    fact_kind: EvidenceFactKind
    derived_from: tuple[str, ...] = ()
    conflict_details: tuple[str, ...] = ()
    source: str = Field(min_length=1, max_length=128)
    scope: HardwareScope
    availability_status: EvidenceAvailabilityStatus
    observation_timestamp: datetime
    limitations: tuple[str, ...] = ()

    @field_validator("fact_id")
    @classmethod
    def _validate_fact_id(cls, val: str) -> str:
        if not _FACT_ID_RE.match(val):
            raise ValueError(f"Invalid deterministic fact_id: {val!r}")
        return val

    @field_validator("observation_timestamp")
    @classmethod
    def _validate_utc(cls, val: datetime) -> datetime:
        return ensure_utc_timestamp(val)

    @model_validator(mode="after")
    def _validate_lineage_rules(self) -> EvidenceFact:
        if self.fact_kind == "derived":
            if not self.derived_from:
                raise ValueError(
                    f"Derived fact {self.fact_id!r} must declare non-empty derived_from."
                )
            if self.fact_id in self.derived_from:
                raise ValueError(
                    f"Derived fact {self.fact_id!r} cannot reference itself."
                )
        elif self.fact_kind == "conflicting":
            if not self.conflict_details and not self.derived_from:
                raise ValueError(
                    f"Conflicting fact {self.fact_id!r} must record conflict_details or derived_from."
                )
        else:
            if self.derived_from:
                raise ValueError(
                    f"Non-derived fact {self.fact_id!r} ({self.fact_kind}) cannot set derived_from."
                )
        return self


def validate_evidence_graph(facts: Sequence[EvidenceFact]) -> tuple[EvidenceFact, ...]:
    """Validate unique fact_ids, valid derived_from targets, and DAG acyclicity."""
    by_id: dict[str, EvidenceFact] = {}
    for fact in facts:
        if fact.fact_id in by_id:
            raise ValueError(f"Duplicate fact_id detected: {fact.fact_id!r}")
        by_id[fact.fact_id] = fact

    for fact in facts:
        for parent_id in fact.derived_from:
            if parent_id not in by_id:
                raise ValueError(
                    f"Fact {fact.fact_id!r} references missing source fact {parent_id!r}."
                )

    # 3-color DFS cycle detection: 0 = unvisited, 1 = visiting, 2 = visited.
    state: dict[str, int] = {}

    def _visit(fid: str) -> None:
        cur = state.get(fid, 0)
        if cur == 1:
            raise ValueError(f"Circular evidence dependency detected involving {fid!r}.")
        if cur == 2:
            return
        state[fid] = 1
        for dep in by_id[fid].derived_from:
            _visit(dep)
        state[fid] = 2

    for fact_id in by_id:
        _visit(fact_id)

    return tuple(facts)


def detect_equivalent_conflicts(
    observations: Sequence[EvidenceFact],
) -> tuple[EvidenceFact, ...]:
    """Detect conflicts only across facts with equivalent (component, attribute, unit, scope).

    Facts describing different hardware scopes (e.g. wsl_virtual_guest vs native_linux_host)
    or different units/attributes are never treated as conflicting.
    """
    grouped: dict[tuple[str, str, str | None, str], list[EvidenceFact]] = {}
    for fact in observations:
        if fact.fact_kind not in ("directly_observed", "derived"):
            continue
        if fact.value is None:
            continue
        key = (fact.component, fact.attribute, fact.unit, fact.scope)
        grouped.setdefault(key, []).append(fact)

    conflicts: list[EvidenceFact] = []
    for (component, attribute, unit, scope), group in grouped.items():
        distinct_values = {repr(item.value): item for item in group}
        if len(distinct_values) <= 1:
            continue
        details = tuple(f"{item.source}: {item.value}" for item in group)
        conflicts.append(
            EvidenceFact(
                fact_id=f"{component}.{attribute}.conflict",
                component=component,  # type: ignore[arg-type]
                attribute=attribute,
                value=None,
                unit=unit,
                fact_kind="conflicting",
                derived_from=tuple(item.fact_id for item in group),
                conflict_details=details,
                source="multi_source_comparison",
                scope=scope,  # type: ignore[arg-type]
                availability_status="partial",
                observation_timestamp=group[0].observation_timestamp,
                limitations=(
                    f"Conflicting values observed across sources for {component}.{attribute} "
                    f"under scope {scope}; neither value was arbitrarily discarded.",
                ),
            )
        )
    return tuple(conflicts)


class EvidenceLedger(BaseModel):
    """Validated collection of non-duplicate, acyclic EvidenceFact records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    facts: tuple[EvidenceFact, ...] = ()

    @model_validator(mode="after")
    def _validate_dag(self) -> EvidenceLedger:
        validate_evidence_graph(self.facts)
        return self
