"""Browser `st.session_state` lifecycle, opaque handle mapping, and bounded caches."""

from __future__ import annotations

import json
import time
from collections.abc import MutableMapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from hardwaregpt.ai.models import ExecutionRoute, StructuredAnswerPresentation, VerifiedFactCitation
from hardwaregpt.conversation.session import SessionNotFoundError
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import DashboardObservationBundle, HardwareGPTService
from hardwaregpt.ui.theme import sanitize_ui_text

KEY_SESSION_HANDLE = "_hwgpt_backend_handle"
KEY_DISPLAY_TURNS = "_hwgpt_ui_turns"
KEY_DASHBOARD_CACHE = "_hwgpt_ui_dashboards"
KEY_CURRENT_PAGE = "_hwgpt_ui_page"
KEY_UI_SUBMISSION_SEQ = "_hwgpt_ui_sub_seq"
KEY_IN_FLIGHT = "_hwgpt_ui_in_flight"
KEY_LAST_STATUS_NOTE = "_hwgpt_ui_status_note"
KEY_PENDING_PROMPT = "_hwgpt_ui_pending_prompt"
KEY_PENDING_TOKEN = "_hwgpt_ui_pending_token"


class UIDisplayTurn(BaseModel):
    """Bounded, privacy-sanitized chat turn stored solely for UI transcript display."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_id: str
    user_text: str = Field(max_length=2048)
    answer_text: str = Field(max_length=4096)
    answer_status: str
    resolved_topic: str
    verified_facts: tuple[VerifiedFactCitation, ...] = ()
    hardware_scopes: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    tools_executed: tuple[str, ...] = ()
    is_historical: bool = False
    historical_timestamp_utc: datetime | None = None
    is_fallback: bool = False
    wall_ms: float = 0.0
    created_at_utc: datetime
    execution_route: ExecutionRoute = "llm_complex"
    llm_calls: int = 0
    turn_number: int | None = None
    presentation: StructuredAnswerPresentation | None = None


def _serialized_turns_bytes(turns: list[UIDisplayTurn]) -> int:
    return sum(len(t.model_dump_json().encode("utf-8")) for t in turns)


def _serialized_dashboards_bytes(cache: dict[str, DashboardObservationBundle]) -> int:
    return sum(len(b.model_dump_json().encode("utf-8")) for b in cache.values())


def enforce_combined_frontend_bounds(
    state: MutableMapping[str, Any],
    *,
    config: UIConfig,
) -> None:
    """Deterministically bound display history (<= 8 turns, <= 32 KiB) & combined UI state (<= 128 KiB)."""
    turns: list[UIDisplayTurn] = list(state.get(KEY_DISPLAY_TURNS, ()))
    cache: dict[str, DashboardObservationBundle] = dict(state.get(KEY_DASHBOARD_CACHE, {}))

    if len(turns) > config.max_display_turns:
        turns = turns[-config.max_display_turns :]

    while turns and _serialized_turns_bytes(turns) > config.max_display_bytes:
        turns.pop(0)

    while (_serialized_turns_bytes(turns) + _serialized_dashboards_bytes(cache)) > config.max_dashboard_state_bytes:
        if turns and len(turns) > 1:
            turns.pop(0)
            continue
        non_overview = [k for k in cache.keys() if k != "overview"]
        if non_overview:
            oldest_k = min(non_overview, key=lambda k: cache[k].observed_mono)
            del cache[oldest_k]
            continue
        if cache:
            oldest_k = min(cache.keys(), key=lambda k: cache[k].observed_mono)
            del cache[oldest_k]
            continue
        if turns:
            turns.pop(0)
            continue
        break

    state[KEY_DISPLAY_TURNS] = turns
    state[KEY_DASHBOARD_CACHE] = cache


def init_browser_state(state: MutableMapping[str, Any]) -> None:
    """Initialize safe defaults in browser state without touching backend OS tools or Ollama."""
    if KEY_DISPLAY_TURNS not in state:
        state[KEY_DISPLAY_TURNS] = []
    if KEY_DASHBOARD_CACHE not in state:
        state[KEY_DASHBOARD_CACHE] = {}
    if KEY_CURRENT_PAGE not in state:
        state[KEY_CURRENT_PAGE] = "AI Assistant"
    if KEY_UI_SUBMISSION_SEQ not in state:
        state[KEY_UI_SUBMISSION_SEQ] = 0
    if KEY_IN_FLIGHT not in state:
        state[KEY_IN_FLIGHT] = False
    if KEY_PENDING_PROMPT not in state:
        state[KEY_PENDING_PROMPT] = None
    if KEY_PENDING_TOKEN not in state:
        state[KEY_PENDING_TOKEN] = None


def get_or_create_backend_session(
    state: MutableMapping[str, Any],
    service: HardwareGPTService,
) -> str:
    """Lazily obtain or recreate an opaque backend session handle across Streamlit reruns."""
    existing = state.get(KEY_SESSION_HANDLE)
    if isinstance(existing, str) and existing:
        try:
            service.get_session_epoch(existing)
            return existing
        except SessionNotFoundError:
            # Expired or closed backend session cannot be resurrected; clear stale UI history too.
            state[KEY_DISPLAY_TURNS] = []
            state[KEY_LAST_STATUS_NOTE] = (
                "Previous session expired due to inactivity; started a new isolated conversation."
            )
    new_handle = service.create_chat_session()
    state[KEY_SESSION_HANDLE] = new_handle
    return new_handle


def reset_browser_conversation(
    state: MutableMapping[str, Any],
    service: HardwareGPTService,
    *,
    new_session: bool = False,
) -> str:
    """Clear UI display history and invalidate backend session cleanly."""
    old_handle = state.get(KEY_SESSION_HANDLE)
    if new_session:
        if isinstance(old_handle, str) and old_handle:
            service.close_chat_session(old_handle)
        new_handle = service.create_chat_session()
        state[KEY_SESSION_HANDLE] = new_handle
    else:
        if isinstance(old_handle, str) and old_handle:
            try:
                service.reset_chat_session(old_handle)
                new_handle = old_handle
            except SessionNotFoundError:
                new_handle = service.create_chat_session()
                state[KEY_SESSION_HANDLE] = new_handle
        else:
            new_handle = service.create_chat_session()
            state[KEY_SESSION_HANDLE] = new_handle

    state[KEY_DISPLAY_TURNS] = []
    state[KEY_IN_FLIGHT] = False
    state[KEY_PENDING_PROMPT] = None
    state[KEY_PENDING_TOKEN] = None
    state[KEY_LAST_STATUS_NOTE] = None
    state[KEY_UI_SUBMISSION_SEQ] = int(state.get(KEY_UI_SUBMISSION_SEQ, 0)) + 1
    return new_handle


def append_ui_display_turn(
    state: MutableMapping[str, Any],
    turn: UIDisplayTurn,
    *,
    config: UIConfig,
) -> None:
    """Append sanitized turn to UI display state while enforcing combined memory caps."""
    turns: list[UIDisplayTurn] = list(state.get(KEY_DISPLAY_TURNS, ()))
    turns.append(turn)
    state[KEY_DISPLAY_TURNS] = turns
    enforce_combined_frontend_bounds(state, config=config)


def store_dashboard_snapshot(
    state: MutableMapping[str, Any],
    bundle: DashboardObservationBundle,
    *,
    config: UIConfig,
) -> None:
    """Store sanitized per-browser-session hardware snapshot cleanly within 128 KiB budget."""
    cache: dict[str, DashboardObservationBundle] = dict(state.get(KEY_DASHBOARD_CACHE, {}))
    cache[bundle.section] = bundle
    state[KEY_DASHBOARD_CACHE] = cache
    enforce_combined_frontend_bounds(state, config=config)


def get_dashboard_snapshot_for_section(
    state: MutableMapping[str, Any],
    section: str,
) -> DashboardObservationBundle | None:
    """Return section-specific bundle or fallback view from latest full overview bundle."""
    cache: dict[str, DashboardObservationBundle] = state.get(KEY_DASHBOARD_CACHE, {})
    if section in cache:
        return cache[section]
    if "overview" in cache:
        return cache["overview"]
    return None


def compute_bundle_age_seconds(bundle: DashboardObservationBundle) -> float:
    return max(0.0, time.monotonic() - bundle.observed_mono)


def get_session_cache_sizes(state: MutableMapping[str, Any]) -> dict[str, int]:
    """Return UTF-8 serialized byte sizes for chat turns, dashboard cache, and combined total."""
    turns: list[UIDisplayTurn] = list(state.get(KEY_DISPLAY_TURNS, ()))
    cache: dict[str, DashboardObservationBundle] = dict(state.get(KEY_DASHBOARD_CACHE, {}))
    chat_bytes = _serialized_turns_bytes(turns)
    dashboard_bytes = _serialized_dashboards_bytes(cache)
    return {
        "chat_bytes": chat_bytes,
        "dashboard_bytes": dashboard_bytes,
        "total_bytes": chat_bytes + dashboard_bytes,
    }


def sanitize_display_user_message(raw: str) -> str:
    return sanitize_ui_text(raw, max_len=2048)
