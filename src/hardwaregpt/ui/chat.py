"""Conversational AI Assistant page built over Phase 6–7 orchestrator & ConversationManager."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from hardwaregpt.conversation.models import ChatTurnResponse
from hardwaregpt.ui.components import render_page_header, render_status_banner
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.session_state import (
    KEY_DISPLAY_TURNS,
    KEY_IN_FLIGHT,
    KEY_LAST_STATUS_NOTE,
    KEY_SESSION_HANDLE,
    KEY_UI_SUBMISSION_SEQ,
    UIDisplayTurn,
    append_ui_display_turn,
    get_or_create_backend_session,
    reset_browser_conversation,
    sanitize_display_user_message,
)
from hardwaregpt.ui.theme import format_status_indicator, render_safe_plain_block, sanitize_ui_text

SUGGESTED_QUESTIONS: tuple[str, ...] = (
    "Tell me about my CPU",
    "How much RAM do I have?",
    "Do I have a dedicated GPU?",
    "Can I upgrade my RAM to 32 GB?",
    "What storage devices are mounted?",
    "Why are motherboard and BIOS details unavailable?",
)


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
        presentation=response.presentation,
    )


def _render_single_turn(st_module: Any, turn: UIDisplayTurn, idx: int) -> None:
    """Render one user/assistant exchange without rendering raw HTML/Markdown links."""
    with st_module.chat_message("user"):
        render_safe_plain_block(st_module, turn.user_text, max_len=2048)

    with st_module.chat_message("assistant"):
        badges: list[str] = [format_status_indicator(turn.answer_status)]
        if turn.is_historical:
            hist_ts = (
                turn.historical_timestamp_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if turn.historical_timestamp_utc is not None
                else "earlier turn"
            )
            badges.append(f"{format_status_indicator('historical')} ({hist_ts})")
        if turn.is_fallback:
            badges.append("Deterministic Grounded Fallback")

        st_module.caption(" | ".join(badges))

        if turn.is_historical:
            hist_note = (
                turn.historical_timestamp_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if turn.historical_timestamp_utc is not None
                else "prior turn"
            )
            st_module.info(
                f"Historical recall notice: this reply cites an earlier observation ({hist_note}), not a fresh inspection."
            )

        render_safe_plain_block(st_module, turn.answer_text, max_len=4096)

        meta_parts = [f"Topic: {turn.resolved_topic}"]
        if turn.hardware_scopes:
            meta_parts.append("Scopes: " + ", ".join(turn.hardware_scopes))
        if turn.tools_executed:
            meta_parts.append("Tools: " + ", ".join(turn.tools_executed))
        meta_parts.append(f"Latency: {turn.wall_ms / 1000.0:.2f}s ({turn.wall_ms:.0f} ms)")
        st_module.caption(" | ".join(meta_parts))

        if turn.limitations:
            with st_module.expander(f"Hardware Scope & Limitations ({len(turn.limitations)})", expanded=False):
                for item in turn.limitations:
                    render_safe_plain_block(st_module, f"• {item}", max_len=360)

        if turn.warnings:
            with st_module.expander(f"Warnings & Notices ({len(turn.warnings)})", expanded=False):
                for item in turn.warnings:
                    render_safe_plain_block(st_module, f"• {item}", max_len=360)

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


def _submit_question(
    st_module: Any,
    *,
    question: str,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    cleaned_question = sanitize_display_user_message(question)
    if not cleaned_question:
        st_module.warning("Please enter a hardware question before submitting.")
        return

    if session_state.get(KEY_IN_FLIGHT, False):
        st_module.warning("A hardware AI request is already in progress for this session.")
        return

    session_handle = get_or_create_backend_session(session_state, service=service)
    seq = int(session_state.get(KEY_UI_SUBMISSION_SEQ, 0)) + 1
    session_state[KEY_UI_SUBMISSION_SEQ] = seq
    token = f"sub-{seq}-{uuid.uuid4().hex[:8]}"

    session_state[KEY_IN_FLIGHT] = True
    try:
        with st_module.spinner(
            f"Waiting for local CPU model ({service.llm_config.model}) — "
            "CPU inference typically takes 30–90 seconds and cannot be cancelled mid-generation..."
        ):
            response, err_msg, epoch_changed = service.submit_chat_turn(
                session_handle,
                cleaned_question,
                submission_token=token,
            )
    finally:
        session_state[KEY_IN_FLIGHT] = False

    if epoch_changed:
        session_state[KEY_LAST_STATUS_NOTE] = err_msg or "Conversation session was reset or expired while waiting; stale response discarded."
        return

    if response is None:
        session_state[KEY_LAST_STATUS_NOTE] = err_msg or "AI assistant failed to produce a response."
        return

    session_state[KEY_LAST_STATUS_NOTE] = None
    ui_turn = _turn_from_response(user_text=cleaned_question, response=response)
    append_ui_display_turn(session_state, ui_turn, config=config)


def render_ai_assistant_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    """Render conversational hardware Q&A view."""
    render_page_header(
        st_module,
        title="AI Hardware Assistant",
        subtitle=(
            "Evidence-grounded local Q&A powered by Ollama (qwen2.5:3b, CPU inference, 4096-token context). "
            "All device claims are rendered from verified Phase 1–7 telemetry."
        ),
    )

    session_handle = get_or_create_backend_session(session_state, service=service)
    health = service.get_ollama_status(force=False)
    if not health.healthy:
        render_status_banner(
            st_module,
            "offline",
            detail=(
                f"Local Ollama service at {health.endpoint} is unreachable ({health.error or 'offline'}). "
                "AI Q&A is unavailable right now, but all Hardware Dashboard tabs work offline."
            ),
        )

    c_new, c_reset, c_info = st_module.columns([1, 1, 2])
    with c_new:
        if st_module.button("New Conversation", key="chat_new_btn", width="stretch"):
            reset_browser_conversation(session_state, service=service, new_session=True)
            session_state[KEY_LAST_STATUS_NOTE] = "Started a fresh isolated conversation session."
            st_module.rerun()
    with c_reset:
        if st_module.button("Reset Memory", key="chat_reset_btn", width="stretch"):
            reset_browser_conversation(session_state, service=service, new_session=False)
            session_state[KEY_LAST_STATUS_NOTE] = "Conversation memory cleared."
            st_module.rerun()
    with c_info:
        ctx = service.get_session_context_view(session_handle)
        topic_label = ctx.active_topic if ctx and ctx.active_topic else "none"
        clarify = (
            f" | Pending clarification: {', '.join(ctx.pending_clarification_candidates)}"
            if ctx and ctx.pending_clarification_candidates
            else ""
        )
        st_module.caption(
            f"Session turns committed: {ctx.turn_count if ctx else 0} | Active topic: {topic_label}{clarify}"
        )

    last_note = session_state.get(KEY_LAST_STATUS_NOTE)
    if isinstance(last_note, str) and last_note:
        st_module.info(sanitize_ui_text(last_note, max_len=400))

    st_module.caption("Suggested Hardware Questions")
    q_cols = st_module.columns(3)
    queued_question: str | None = None
    for idx, prompt in enumerate(SUGGESTED_QUESTIONS):
        with q_cols[idx % 3]:
            if st_module.button(prompt, key=f"suggested_q_{idx}", width="stretch"):
                queued_question = prompt

    turns: list[UIDisplayTurn] = list(session_state.get(KEY_DISPLAY_TURNS, ()))
    if not turns:
        with st_module.container(border=True):
            st_module.markdown("**Ready for your hardware question.**")
            st_module.caption(
                "Try a suggested prompt above or ask a follow-up question below. "
                "WSL guest metrics are distinguished from verified physical host hardware."
            )
    else:
        for idx, turn in enumerate(turns):
            _render_single_turn(st_module, turn, idx)

    user_input = st_module.chat_input(
        "Ask about your Linux/WSL2 hardware (e.g., CPU, RAM, storage, GPU, motherboard, BIOS)...",
        key="ai_chat_input",
    )

    chosen_prompt = queued_question or user_input
    if chosen_prompt:
        _submit_question(
            st_module,
            question=chosen_prompt,
            service=service,
            session_state=session_state,
            config=config,
        )
        st_module.rerun()
