"""Evidence and provenance models for HardwareGPT Phase 4."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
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


_BYTE_EQUIV_MULTIPLIERS: dict[str, int] = {
    "b": 1,
    "bytes": 1,
    "byte": 1,
    "kb": 1000,
    "kib": 1024,
    "mb": 1000**2,
    "mib": 1024**2,
    "gb": 1000**3,
    "gib": 1024**3,
    "tb": 1000**4,
    "tib": 1024**4,
}

_FREQ_EQUIV_MULTIPLIERS: dict[str, int] = {
    "hz": 1,
    "khz": 1000,
    "mhz": 1000**2,
    "ghz": 1000**3,
}


def _canonicalize_fact_for_conflict(
    fact: EvidenceFact,
) -> tuple[str, Decimal | str | bool, int]:
    """Map fact (unit, value) to (dimension_key, canonical_value, unit_scale).

    Returns (dimension_key, comparable_value, unit_multiplier).
    Bytes and frequency dimensions are normalized to exact bytes/Hz so
    1 GiB == 1024 MiB and 1 GB == 1000 MB are recognized as consistent,
    while MT/s transfer rates stay strictly separate from frequency Hz/MHz.
    """
    unit_key = (fact.unit or "").strip().lower()
    val = fact.value

    if (
        unit_key in _BYTE_EQUIV_MULTIPLIERS
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
    ):
        mult = _BYTE_EQUIV_MULTIPLIERS[unit_key]
        return ("bytes", Decimal(str(val)) * Decimal(mult), mult)

    if (
        unit_key in _FREQ_EQUIV_MULTIPLIERS
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
    ):
        mult = _FREQ_EQUIV_MULTIPLIERS[unit_key]
        return ("frequency_hz", Decimal(str(val)) * Decimal(mult), mult)

    if unit_key == "mt/s":
        return ("transfer_rate_mts", Decimal(str(val)) if isinstance(val, (int, float)) and not isinstance(val, bool) else str(val), 1)

    return (f"unit:{unit_key}", val if isinstance(val, bool) else str(val), 1)


def _values_conflict(
    canon_a: tuple[str, Decimal | str | bool, int],
    fact_a: EvidenceFact,
    canon_b: tuple[str, Decimal | str | bool, int],
    fact_b: EvidenceFact,
) -> bool:
    dim, val_a, mult_a = canon_a
    _, val_b, mult_b = canon_b
    if isinstance(val_a, Decimal) and isinstance(val_b, Decimal):
        diff = abs(val_a - val_b)
        if diff == 0:
            return False
        # Allow 2-decimal-place display rounding tolerance ONLY when at least one fact is derived/float.
        has_display_rounding = (
            fact_a.fact_kind == "derived"
            or fact_b.fact_kind == "derived"
            or isinstance(fact_a.value, float)
            or isinstance(fact_b.value, float)
        )
        if has_display_rounding and dim in ("bytes", "frequency_hz"):
            coarser_mult = max(mult_a, mult_b)
            tolerance = Decimal("0.005") * Decimal(coarser_mult)
            if diff <= tolerance:
                return False
        return True
    return val_a != val_b


def detect_equivalent_conflicts(
    observations: Sequence[EvidenceFact],
) -> tuple[EvidenceFact, ...]:
    """Detect conflicts across facts with equivalent (component, attribute, dimension, scope).

    Handles cross-unit equivalence (e.g. 1 GiB == 1024 MiB, 1 GB == 1000 MB)
    and display-rounding tolerance without conflating scopes or MHz vs MT/s.
    """
    grouped: dict[tuple[str, str, str, str], list[tuple[EvidenceFact, tuple[str, Decimal | str | bool, int]]]] = {}
    for fact in observations:
        if fact.fact_kind not in ("directly_observed", "derived"):
            continue
        if fact.value is None:
            continue
        canon = _canonicalize_fact_for_conflict(fact)
        key = (fact.component, fact.attribute, canon[0], fact.scope)
        grouped.setdefault(key, []).append((fact, canon))

    conflicts: list[EvidenceFact] = []
    for (component, attribute, _dim, scope), group in grouped.items():
        if len(group) <= 1:
            continue
        anchor_fact, anchor_canon = group[0]
        has_conflict = any(
            _values_conflict(anchor_canon, anchor_fact, other_canon, other_fact)
            for other_fact, other_canon in group[1:]
        )
        if not has_conflict:
            continue

        details = tuple(
            f"{item.source}: {item.value}{(' ' + item.unit) if item.unit else ''}"
            for item, _ in group
        )
        unique_units = {item.unit for item, _ in group}
        report_unit = anchor_fact.unit if len(unique_units) == 1 else None
        conflicts.append(
            EvidenceFact(
                fact_id=f"{component}.{attribute}.conflict",
                component=component,  # type: ignore[arg-type]
                attribute=attribute,
                value=None,
                unit=report_unit,
                fact_kind="conflicting",
                derived_from=tuple(item.fact_id for item, _ in group),
                conflict_details=details,
                source="multi_source_comparison",
                scope=scope,  # type: ignore[arg-type]
                availability_status="partial",
                observation_timestamp=anchor_fact.observation_timestamp,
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
