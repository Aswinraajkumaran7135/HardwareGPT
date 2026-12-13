"""Individual fact-level freshness classification and turn-qualified historical provenance."""

from __future__ import annotations

import re
from collections.abc import Sequence

from hardwaregpt.ai.models import VerifiedFactCitation
from hardwaregpt.conversation.models import (
    ConversationTurn,
    FreshnessKind,
    HistoricalObservationRecord,
)
from hardwaregpt.normalization.evidence import HardwareComponentName

_DYNAMIC_FACT_PREFIXES = (
    "memory.guest.",
    "storage.fs.",
    "cpu.frequency",
    "cpu.logical_cpus",
)
_DYNAMIC_ATTR_HINTS = ("available", "used", "utilization", "swap", "driver", "dxg")


def classify_fact_freshness(fact: VerifiedFactCitation) -> FreshnessKind:
    """Classify telemetry freshness at the individual fact level."""
    if fact.fact_kind == "conflicting":
        return "conflicting"
    if fact.availability_status in ("unavailable", "unknown"):
        return "unavailable"
    fid = fact.fact_id.lower()
    attr = fact.attribute.lower()
    if any(fid.startswith(pref) for pref in _DYNAMIC_FACT_PREFIXES):
        return "dynamic"
    if fact.component == "gpu" and any(k in fid or k in attr for k in _DYNAMIC_ATTR_HINTS):
        return "dynamic"
    if any(tok in attr for tok in ("available", "used", "utilization", "swap")):
        return "dynamic"
    return "stable"


def summarize_component_freshness(facts: Sequence[VerifiedFactCitation]) -> FreshnessKind:
    """Compute conservative freshness summary across a component's facts."""
    kinds = [classify_fact_freshness(f) for f in facts]
    if "conflicting" in kinds:
        return "conflicting"
    if "dynamic" in kinds:
        return "dynamic"
    if "stable" in kinds:
        return "stable"
    return "unavailable"


def build_turn_qualified_citations(
    facts: Sequence[VerifiedFactCitation],
    *,
    turn_index: int,
) -> tuple[VerifiedFactCitation, ...]:
    """Prefix historical fact IDs and derived_from parents with `t{turn_index}.` cleanly."""
    if not facts:
        return ()
    prefix = f"t{turn_index}."
    valid_raw_ids = {f.fact_id for f in facts}
    qualified: list[VerifiedFactCitation] = []
    for fact in facts:
        # Preserve closed dependency links inside the recorded turn slice
        new_deps = tuple(f"{prefix}{dep}" for dep in fact.derived_from if dep in valid_raw_ids)
        # Ensure we do not double-prefix if already prefixed
        qid = fact.fact_id if re.match(r"^t\d+\.", fact.fact_id) else f"{prefix}{fact.fact_id}"
        qualified.append(
            fact.model_copy(
                update={
                    "fact_id": qid[:128],
                    "derived_from": new_deps,
                }
            )
        )
    return tuple(qualified)


def build_historical_records_from_facts(
    facts: Sequence[VerifiedFactCitation],
    *,
    turn_index: int,
    fallback_limitations: Sequence[str] = (),
) -> dict[str, HistoricalObservationRecord]:
    """Group turn-qualified historical records by component while preserving provenance."""
    by_comp: dict[HardwareComponentName, list[VerifiedFactCitation]] = {}
    for fact in facts:
        by_comp.setdefault(fact.component, []).append(fact)

    out: dict[str, HistoricalObservationRecord] = {}
    for comp, comp_facts in by_comp.items():
        q_facts = build_turn_qualified_citations(comp_facts, turn_index=turn_index)
        first = q_facts[0]
        all_limits: list[str] = []
        for f in q_facts:
            for lim in f.limitations:
                if lim and lim not in all_limits:
                    all_limits.append(lim)
        for lim in fallback_limitations:
            if lim and lim not in all_limits:
                all_limits.append(lim)

        avail_set = {f.availability_status for f in q_facts}
        if "available" in avail_set:
            comp_avail = "partial" if ("unavailable" in avail_set or "unknown" in avail_set) else "available"
        elif "partial" in avail_set:
            comp_avail = "partial"
        else:
            comp_avail = first.availability_status

        out[comp] = HistoricalObservationRecord(
            turn_index=turn_index,
            component=comp,
            observed_at_utc=first.observation_timestamp,
            freshness=summarize_component_freshness(comp_facts),
            scope=first.scope,
            availability_status=comp_avail,
            facts=q_facts,
            limitations=tuple(all_limits[:8]),
        )
    return out


def format_historical_recall_answer(
    *,
    target_components: Sequence[HardwareComponentName],
    requested_turn_index: int | None,
    retained_turns: Sequence[ConversationTurn],
    historical_by_component: dict[str, HistoricalObservationRecord],
) -> tuple[bool, str, tuple[VerifiedFactCitation, ...], tuple[str, ...]]:
    """Build an explicitly labeled historical observation answer without substituting stale data.

    Returns (found_exact, answer_text, citations, limitations).
    """
    retained_turn_indices = {t.turn_index for t in retained_turns}

    # Case 1: User explicitly asked for an earlier turn number (e.g., "turn 1")
    if requested_turn_index is not None:
        if requested_turn_index not in retained_turn_indices:
            return (
                False,
                f"Historical Observation Unavailable: Turn {requested_turn_index} is no longer retained in session memory "
                "(either evicted under the bounded turn/byte limit or never recorded), and newer observations are not substituted.",
                (),
                (f"Requested historical turn {requested_turn_index} is no longer present in retained session state.",),
            )
        # Check whether retained historical records match THAT exact requested turn index
        matching_recs = [
            rec
            for rec in historical_by_component.values()
            if rec.turn_index == requested_turn_index
            and (not target_components or rec.component in target_components)
        ]
        if not matching_recs:
            turn_obj = next(t for t in retained_turns if t.turn_index == requested_turn_index)
            if not turn_obj.inspected_components:
                return (
                    False,
                    f"Historical Observation Unavailable: Turn {requested_turn_index} is no longer retained with verified hardware observations "
                    "(previous session state was reset or cleared).",
                    (),
                    (f"Turn {requested_turn_index} contains no retained hardware observations.",),
                )
            return (
                True,
                f"[HISTORICAL OBSERVATION — Turn {turn_obj.turn_index}, recorded at {turn_obj.observed_at_utc.isoformat()}]\n"
                f"Previous turn summary ({turn_obj.resolved_topic}, status={turn_obj.answer_status}): {turn_obj.answer_summary}\n"
                "Note: Detailed historical evidence facts for that earlier turn have been superseded or evicted.",
                (),
                tuple(turn_obj.limitations) or ("Historical observation summary only; not a live telemetry check.",),
            )
        return _render_historical_records(matching_recs)

    # Case 2: Most recent historical observation for the resolved component(s)
    candidates = [
        rec
        for comp, rec in historical_by_component.items()
        if (not target_components or comp in target_components)
    ]
    if not candidates:
        return (
            False,
            "No historical observation for the requested hardware component is available in this session. "
            "Ask directly about current hardware to run a fresh inspection.",
            (),
            ("No retained historical hardware record matched the requested component.",),
        )
    return _render_historical_records(candidates)


def _render_historical_records(
    records: Sequence[HistoricalObservationRecord],
) -> tuple[bool, str, tuple[VerifiedFactCitation, ...], tuple[str, ...]]:
    lines: list[str] = []
    facts: list[VerifiedFactCitation] = []
    limits: list[str] = [
        "Historical observation only — recorded earlier in this session; ask a live hardware question for fresh inspection."
    ]
    for rec in records:
        ts_str = rec.observed_at_utc.isoformat().replace("+00:00", "Z")
        lines.append(
            f"[HISTORICAL OBSERVATION — Turn {rec.turn_index}, recorded at {ts_str}, scope={rec.scope}, status={rec.availability_status}]"
        )
        for fact in rec.facts[:16]:
            unit_str = f" {fact.unit}" if fact.unit else ""
            lines.append(f"  - {fact.fact_id}: {fact.value}{unit_str} [{fact.fact_kind}, src={fact.source}]")
            facts.append(fact)
        for lim in rec.limitations:
            if lim not in limits:
                limits.append(lim)
    return True, "\n".join(lines), tuple(facts), tuple(limits[:8])
