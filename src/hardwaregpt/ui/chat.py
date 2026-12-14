"""Conversational AI Assistant page with welcome screen, immediate transition, and structured cards."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from hardwaregpt.ai.presentation import humanize_scope
from hardwaregpt.conversation.models import ChatTurnResponse
from hardwaregpt.ui.assets import HARDWAREGPT_FAVICON_DATA_URI, HARDWAREGPT_LOGO_SVG
from hardwaregpt.ui.components import render_status_banner
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.session_state import (
    KEY_DISPLAY_TURNS,
    KEY_IN_FLIGHT,
    KEY_LAST_STATUS_NOTE,
    KEY_PENDING_PROMPT,
    KEY_PENDING_TOKEN,
    KEY_UI_SUBMISSION_SEQ,
    UIDisplayTurn,
    append_ui_display_turn,
    get_or_create_backend_session,
    sanitize_display_user_message,
)
from hardwaregpt.ui.theme import get_package_version, render_safe_plain_block, sanitize_ui_text

SUGGESTED_CARDS: tuple[tuple[str, str], ...] = (
    ("⚙️ Processor & Topology", "Tell me about my CPU"),
    ("🧠 Guest Memory", "How much RAM do I have?"),
    ("🎮 Graphics & /dev/dxg", "Do I have a dedicated GPU?"),
    ("🔧 RAM Upgrades", "Can I upgrade my RAM to 32 GB?"),
    ("💾 Virtual & Mounted Storage", "What storage devices are mounted?"),
    ("🛡️ Board & Firmware", "Why are motherboard and BIOS details unavailable?"),
)

_HUMAN_STATUS_LABELS: dict[str, str] = {
    "answered": "Verified answer",
    "partial": "Partial verification",
    "unavailable": "Unavailable telemetry",
    "clarification_required": "Clarification needed",
    "refused": "Policy refusal",
    "error": "Inspection error",
}

_ROUTE_BADGES: dict[str, str] = {
    "deterministic": "Deterministic Fast Path (0 LLM calls)",
    "llm_general": "Local AI Explanation",
    "llm_complex": "Hybrid AI + Verified Telemetry",
    "clarification": "Clarification Needed",
    "historical": "Historical Session Recall",
    "refusal": "Policy Refusal",
    "error": "Unavailable / Error",
}


def _turn_from_response(
    *,
    user_text: str,
    response: ChatTurnResponse,
) -> UIDisplayTurn:
    """Convert backend ChatTurnResponse into bounded, sanitized UIDisplayTurn."""
    env = response.ask_envelope
    tools_executed = tuple(
        sanitize_ui_text(t.tool_id, max_len=64)
        for t in (env.tool_executions[:8] if env is not None else ())
    )
    used_fallback = bool(env.is_deterministic_fallback) if env is not None else False
    llm_calls = (
        int(env.orchestration_metrics.rounds_executed)
        if env is not None and response.execution_route in ("llm_general", "llm_complex")
        else 0
    )
    sanitized_facts = tuple(
        f.model_copy(
            update={
                "fact_id": sanitize_ui_text(f.fact_id, max_len=96),
                "attribute": sanitize_ui_text(f.attribute, max_len=96),
                "source": sanitize_ui_text(f.source, max_len=64),
                "value": (
                    sanitize_ui_text(f.value, max_len=200)
                    if isinstance(f.value, str)
                    else f.value
                ),
            }
        )
        for f in response.verified_facts[:24]
    )
    return UIDisplayTurn(
        turn_id=f"turn-{uuid.uuid4().hex[:10]}",
        user_text=sanitize_display_user_message(user_text),
        answer_text=sanitize_ui_text(response.answer_text, max_len=4096, preserve_newlines=True),
        answer_status=sanitize_ui_text(response.answer_status, max_len=64),
        resolved_topic=sanitize_ui_text(response.resolved_topic, max_len=64),
        verified_facts=sanitized_facts,
        hardware_scopes=tuple(sanitize_ui_text(s, max_len=48) for s in response.hardware_scopes[:8]),
        limitations=tuple(sanitize_ui_text(item, max_len=360) for item in response.limitations[:8]),
        warnings=tuple(sanitize_ui_text(item, max_len=360) for item in response.warnings[:8]),
        tools_executed=tools_executed,
        is_historical=bool(response.is_historical_response),
        historical_timestamp_utc=response.historical_timestamp_utc,
        is_fallback=used_fallback,
        wall_ms=float(response.total_wall_ms),
        created_at_utc=datetime.now(timezone.utc),
        execution_route=response.execution_route,
        llm_calls=llm_calls,
        turn_number=response.session_turn_index,
        presentation=response.presentation,
    )


def _render_user_bubble(st_module: Any, user_text: str) -> None:
    """Render compact user prompt bubble cleanly right-aligned."""
    _pad, col_user = st_module.columns([0.34, 0.66])
    with col_user:
        st_module.markdown("<div class='hwgpt-user-label'>You</div>", unsafe_allow_html=True)
        with st_module.container(border=True):
            render_safe_plain_block(st_module, user_text, max_len=2048)


def _render_structured_body(st_module: Any, turn: UIDisplayTurn, idx: int, *, is_latest: bool) -> str | None:
    """Render readable paragraphs, spec cards, tables, and optional follow-up triggers."""
    pres = turn.presentation
    queued_follow_up: str | None = None

    if pres is None:
        render_safe_plain_block(st_module, turn.answer_text, max_len=4096)
        return None

    intro = sanitize_ui_text(pres.intro, max_len=400, preserve_newlines=True)
    direct = sanitize_ui_text(pres.direct_answer, max_len=1200, preserve_newlines=True)
    combined = f"{intro}\n\n{direct}" if (direct and direct != intro) else intro
    render_safe_plain_block(st_module, combined, max_len=1650)

    if pres.spec_cards:
        # Adapt column density so long model strings wrap cleanly across desktop/tablet/mobile.
        has_long_val = any(len(f"{c.value} {c.unit or ''}".strip()) > 22 for c in pres.spec_cards)
        cols_per_row = 2 if has_long_val else min(3, len(pres.spec_cards))
        for start in range(0, len(pres.spec_cards), cols_per_row):
            row_cards = pres.spec_cards[start : start + cols_per_row]
            cols = st_module.columns(len(row_cards))
            for c_idx, card in enumerate(row_cards):
                with cols[c_idx]:
                    with st_module.container(border=True):
                        st_module.caption(sanitize_ui_text(card.label, max_len=80))
                        val_disp = sanitize_ui_text(
                            f"{card.value} {card.unit}".strip() if card.unit else card.value,
                            max_len=160,
                        )
                        render_safe_plain_block(st_module, val_disp, max_len=160)
                        if card.scope_label:
                            st_module.caption(sanitize_ui_text(card.scope_label, max_len=96))

    if pres.bullets:
        bullet_block = "\n".join(f"• {sanitize_ui_text(b, max_len=240)}" for b in pres.bullets)
        render_safe_plain_block(st_module, bullet_block, max_len=2400)

    if pres.spec_table_rows:
        safe_rows = [
            {sanitize_ui_text(k, max_len=40): sanitize_ui_text(v, max_len=120) for k, v in row.items()}
            for row in pres.spec_table_rows
        ]
        st_module.dataframe(safe_rows, width="stretch", hide_index=True)

    if pres.explanation_title and pres.explanation_text:
        title_safe = sanitize_ui_text(pres.explanation_title, max_len=96)
        expl_safe = sanitize_ui_text(pres.explanation_text, max_len=800, preserve_newlines=True)
        st_module.info(f"{title_safe}: {expl_safe}")

    if pres.technical_details:
        with st_module.expander(f"Technical Details ({len(pres.technical_details)})", expanded=False):
            for td in pres.technical_details:
                render_safe_plain_block(st_module, f"• {td}", max_len=360)

    if is_latest and pres.follow_up_suggestions:
        st_module.caption("Suggested follow-ups")
        cols_per_row = min(2, len(pres.follow_up_suggestions))
        for f_start in range(0, len(pres.follow_up_suggestions), cols_per_row):
            f_slice = pres.follow_up_suggestions[f_start : f_start + cols_per_row]
            f_cols = st_module.columns(len(f_slice))
            for f_idx, f_prompt in enumerate(f_slice):
                clean_fp = sanitize_ui_text(f_prompt, max_len=120)
                with f_cols[f_idx]:
                    if st_module.button(
                        clean_fp,
                        key=f"followup_{idx}_{f_start + f_idx}",
                        width="stretch",
                    ):
                        queued_follow_up = clean_fp

    return queued_follow_up


def _render_single_turn(
    st_module: Any,
    turn: UIDisplayTurn,
    idx: int,
    *,
    is_latest: bool,
) -> str | None:
    """Render one compact right-aligned user bubble + assistant card with microchip avatar."""
    _render_user_bubble(st_module, turn.user_text)

    queued_follow_up: str | None = None
    with st_module.chat_message("assistant", avatar=HARDWAREGPT_FAVICON_DATA_URI):
        status_label = _HUMAN_STATUS_LABELS.get(turn.answer_status, turn.answer_status.replace("_", " ").capitalize())
        time_label = f"{turn.wall_ms / 1000.0:.2f} s" if turn.wall_ms >= 1000.0 else f"{turn.wall_ms:.0f} ms"
        header_parts: list[str] = [status_label]
        if turn.is_historical:
            hist_ts = (
                turn.historical_timestamp_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                if turn.historical_timestamp_utc is not None
                else "earlier turn"
            )
            header_parts.append(f"Previous observation ({hist_ts})")
        header_parts.append(time_label)
        st_module.caption(" • ".join(header_parts))

        if turn.is_historical:
            hist_note = (
                turn.historical_timestamp_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if turn.historical_timestamp_utc is not None
                else "prior turn"
            )
            st_module.info(
                f"Historical recall notice: cites an earlier session observation ({hist_note}), not a fresh check."
            )

        queued_follow_up = _render_structured_body(st_module, turn, idx, is_latest=is_latest)

        eff_limits = (
            turn.presentation.limitations
            if turn.presentation and turn.presentation.limitations
            else turn.limitations
        )
        if eff_limits:
            with st_module.expander(f"Hardware Scope & Limitations ({len(eff_limits)})", expanded=False):
                for item in eff_limits:
                    render_safe_plain_block(st_module, f"• {item}", max_len=360)

        if turn.warnings:
            with st_module.expander(f"Notices ({len(turn.warnings)})", expanded=False):
                for item in turn.warnings:
                    render_safe_plain_block(st_module, f"• {item}", max_len=360)

        route_label = _ROUTE_BADGES.get(turn.execution_route, turn.execution_route)
        with st_module.expander("Response Diagnostics", expanded=False):
            diag_lines = [
                f"Turn: {turn.turn_number if turn.turn_number is not None else idx + 1}",
                f"Active topic: {turn.resolved_topic}",
                f"Execution route: {route_label}",
                f"LLM calls: {turn.llm_calls}",
                f"Response time: {time_label}",
                f"Tools executed: {', '.join(turn.tools_executed) if turn.tools_executed else 'none'}",
                f"Grounded fallback used: {'yes' if turn.is_fallback else 'no'}",
            ]
            if turn.hardware_scopes:
                human_scopes = [humanize_scope(s) for s in turn.hardware_scopes]
                diag_lines.append(f"Hardware scopes: {', '.join(human_scopes)}")
            render_safe_plain_block(st_module, "\n".join(diag_lines), max_len=600)

        with st_module.expander(f"Verified Evidence & Provenance ({len(turn.verified_facts)} facts)", expanded=False):
            if not turn.verified_facts:
                st_module.caption("No device-specific evidence facts attached to this response.")
            else:
                fact_rows = [
                    {
                        "Fact ID": sanitize_ui_text(f.fact_id, max_len=96),
                        "Component": sanitize_ui_text(f.component, max_len=64),
                        "Attribute": sanitize_ui_text(f.attribute, max_len=96),
                        "Value": "null" if f.value is None else sanitize_ui_text(str(f.value), max_len=200),
                        "Unit": sanitize_ui_text(f.unit or "-", max_len=24),
                        "Scope": sanitize_ui_text(f.scope, max_len=48),
                        "Source": sanitize_ui_text(f.source, max_len=48),
                    }
                    for f in turn.verified_facts
                ]
                st_module.dataframe(fact_rows, width="stretch", hide_index=True)

    return queued_follow_up


def _queue_submission(
    st_module: Any,
    *,
    raw_question: str,
    session_state: Any,
) -> None:
    """Validate and queue a prompt atomically, triggering an immediate UI transition rerun."""
    cleaned = sanitize_display_user_message(raw_question)
    if not cleaned:
        st_module.warning("Please enter a hardware question before submitting.")
        return

    if session_state.get(KEY_IN_FLIGHT, False) or session_state.get(KEY_PENDING_PROMPT):
        st_module.warning("A hardware request is already being processed for this session.")
        return

    seq = int(session_state.get(KEY_UI_SUBMISSION_SEQ, 0)) + 1
    session_state[KEY_UI_SUBMISSION_SEQ] = seq
    session_state[KEY_PENDING_PROMPT] = cleaned
    session_state[KEY_PENDING_TOKEN] = f"sub-{seq}-{uuid.uuid4().hex[:10]}"
    session_state[KEY_IN_FLIGHT] = True
    st_module.rerun()


def _execute_pending_submission(
    st_module: Any,
    *,
    pending_prompt: str,
    pending_token: str | None,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    """Display the submitted prompt + honest spinner, execute safely, then transition cleanly."""
    _render_user_bubble(st_module, pending_prompt)
    session_handle = get_or_create_backend_session(session_state, service=service)
    token = pending_token or f"sub-fallback-{uuid.uuid4().hex[:10]}"

    with st_module.chat_message("assistant", avatar=HARDWAREGPT_FAVICON_DATA_URI):
        with st_module.spinner(
            "Inspecting approved hardware telemetry / processing local assistant response..."
        ):
            try:
                response, err_msg, epoch_changed = service.submit_chat_turn(
                    session_handle,
                    pending_prompt,
                    submission_token=token,
                )
            finally:
                session_state[KEY_PENDING_PROMPT] = None
                session_state[KEY_PENDING_TOKEN] = None
                session_state[KEY_IN_FLIGHT] = False

    if epoch_changed:
        session_state[KEY_LAST_STATUS_NOTE] = (
            err_msg or "Conversation session was reset or expired while processing; late reply discarded."
        )
    elif response is None:
        session_state[KEY_LAST_STATUS_NOTE] = err_msg or "Assistant failed to produce a response."
    else:
        session_state[KEY_LAST_STATUS_NOTE] = None
        ui_turn = _turn_from_response(user_text=pending_prompt, response=response)
        append_ui_display_turn(session_state, ui_turn, config=config)

    st_module.rerun()


def render_ai_assistant_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    """Render 4-region ChatGPT-style interface: compact fixed header, scrollable chat, bottom input."""
    get_or_create_backend_session(session_state, service=service)
    health = service.get_ollama_status(force=False)
    turns: list[UIDisplayTurn] = list(session_state.get(KEY_DISPLAY_TURNS, ()))
    pending_prompt = session_state.get(KEY_PENDING_PROMPT)
    pending_token = session_state.get(KEY_PENDING_TOKEN)
    is_busy = bool(session_state.get(KEY_IN_FLIGHT, False) or pending_prompt)

    in_conversation_mode = bool(turns) or bool(pending_prompt)
    queued_question: str | None = None
    pkg_ver = get_package_version()
    model_name = sanitize_ui_text(health.model, max_len=48)
    status_tag = f"Local AI ({model_name})" if health.healthy else "Deterministic Mode (Ollama offline)"

    # Region 2: Persistent compact header (no duplicate New Chat / Reset Memory buttons)
    with st_module.container(key="hwgpt_chat_header", border=False):
        st_module.markdown(
            "<div class='hwgpt-header-row'>"
            "<div class='hwgpt-header-title'>HardwareGPT Assistant</div>"
            f"<div class='hwgpt-header-sub'>v{pkg_ver} • {status_tag} • Read-only (no sudo)</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Region 3: Independently scrollable conversation container (scrolls without hiding header or sidebar)
    scroll_box = st_module.container(
        key="hwgpt_chat_scroll",
        height=540,
        border=False,
        autoscroll=True,
    )
    pending_slot: Any = None
    with scroll_box:
        last_note = session_state.get(KEY_LAST_STATUS_NOTE)
        if isinstance(last_note, str) and last_note:
            st_module.info(sanitize_ui_text(last_note, max_len=400))

        if not in_conversation_mode:
            st_module.markdown(
                f"<div class='hwgpt-hero'>{HARDWAREGPT_LOGO_SVG}"
                "<div class='hwgpt-hero-title'>How can I help with your hardware?</div>"
                "<div class='hwgpt-hero-sub'>Read-only Linux & WSL2 hardware assistant. "
                "Hardware lookups execute deterministically in milliseconds; deeper explanations run locally via Ollama.</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            if not health.healthy:
                render_status_banner(
                    st_module,
                    "offline",
                    detail=(
                        f"Ollama at {health.endpoint} is offline. "
                        "Deterministic hardware questions & Hardware Dashboard tabs still work offline."
                    ),
                )

            st_module.caption("Suggested hardware questions")
            cols = st_module.columns(2)
            for idx, (category_label, prompt) in enumerate(SUGGESTED_CARDS):
                with cols[idx % 2]:
                    with st_module.container(border=True):
                        st_module.caption(category_label)
                        if st_module.button(
                            prompt,
                            key=f"suggested_q_{idx}",
                            disabled=is_busy,
                            width="stretch",
                        ):
                            queued_question = prompt
        else:
            for idx, turn in enumerate(turns):
                fu = _render_single_turn(
                    st_module,
                    turn,
                    idx,
                    is_latest=(idx == len(turns) - 1 and not pending_prompt),
                )
                if fu and not is_busy:
                    queued_question = fu

            pending_slot = st_module.empty()
            # Keep comfortable bottom clearance inside scrollable area above bottom chat input
            st_module.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Region 4: Bottom-docked chat input outside the scrollable conversation container
    user_input = st_module.chat_input(
        "Ask about your CPU, RAM, storage, GPU, motherboard, BIOS, or WSL2 environment...",
        key="ai_chat_input",
        disabled=is_busy,
    )

    if isinstance(pending_prompt, str) and pending_prompt and pending_slot is not None:
        with pending_slot.container():
            _execute_pending_submission(
                st_module,
                pending_prompt=pending_prompt,
                pending_token=pending_token if isinstance(pending_token, str) else None,
                service=service,
                session_state=session_state,
                config=config,
            )
        return

    chosen_prompt = queued_question or user_input
    if chosen_prompt:
        _queue_submission(
            st_module,
            raw_question=chosen_prompt,
            session_state=session_state,
        )
