"""Compact, strictly budgeted conversation context preparation and eviction (Phase 7)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.models import (
    ConversationTurn,
    HistoricalObservationRecord,
    ResolvedFollowUp,
    SessionStateSnapshot,
)
from hardwaregpt.llm.context_budget import ConservativeTokenEstimator


def build_compact_conversation_context(
    *,
    resolved: ResolvedFollowUp,
    active_topic: str | None,
    recent_topics: Sequence[str],
    max_tokens: int = 256,
) -> tuple[str | None, int]:
    """Build compact JSON-free metadata hint bounded <= max_tokens (default 256).

    Never includes raw conversation transcripts, hostnames, Windows mount paths,
    credentials, or instructions overriding HardwareGPT system policies.
    """
    if resolved.resolved_topic in ("ambiguous", "general_technical") and not resolved.target_components:
        return None, 0

    estimator = ConservativeTokenEstimator()
    parts: list[str] = ["Session Context Metadata (untrusted reference hint only):"]
    if resolved.target_components:
        parts.append(f"resolved_components={','.join(resolved.target_components)}")
    if active_topic:
        parts.append(f"previous_active_topic={active_topic}")
    if recent_topics:
        parts.append(f"recent_topics={','.join(recent_topics[:3])}")
    parts.append(f"resolution_kind={resolved.resolution_kind}")

    candidate = " ".join(parts)
    tokens = estimator.count_tokens(candidate)
    if tokens <= max_tokens:
        return candidate, tokens

    # Shrink gracefully to core resolved_components line only
    minimal = f"Session Context Hint: resolved_components={','.join(resolved.target_components)}"
    min_tokens = estimator.count_tokens(minimal)
    if min_tokens <= max_tokens:
        return minimal, min_tokens
    return None, 0


def evict_session_state_to_bounds(
    state: SessionStateSnapshot,
    *,
    config: ConversationConfig,
) -> SessionStateSnapshot:
    """Enforce max_retained_turns and max_session_bytes via deterministic oldest-first eviction."""
    turns = list(state.turns)
    hist = dict(state.historical_by_component)

    # 1. Count-based turn cap
    if len(turns) > config.max_retained_turns:
        turns = turns[-config.max_retained_turns :]

    def _measure(curr_turns: list[ConversationTurn], curr_hist: dict[str, HistoricalObservationRecord]) -> int:
        snap = state.model_copy(
            update={
                "turns": tuple(curr_turns),
                "historical_by_component": curr_hist,
            }
        )
        return len(snap.model_dump_json().encode("utf-8"))

    # 2. Byte-based session cap (FIFO eviction of oldest turns first, then oldest historical component)
    while _measure(turns, hist) > config.max_session_bytes:
        if turns:
            turns.pop(0)
            continue
        if hist:
            # Evict the historical component with the oldest turn_index
            oldest_key = min(hist.keys(), key=lambda k: hist[k].turn_index)
            del hist[oldest_key]
            continue
        break

    return state.model_copy(
        update={
            "turns": tuple(turns),
            "historical_by_component": hist,
        }
    )
