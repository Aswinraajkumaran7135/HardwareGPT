"""High-level multi-turn conversation manager coordinating session store, resolver, and orchestrator."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.grounding import QuestionIntent
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.context import build_compact_conversation_context
from hardwaregpt.conversation.freshness import (
    build_historical_records_from_facts,
    format_historical_recall_answer,
)
from hardwaregpt.conversation.models import (
    ChatTurnResponse,
    ConversationTurn,
    PendingClarification,
    ResolvedFollowUp,
    SessionContextView,
)
from hardwaregpt.conversation.resolver import format_clarification_prompt, resolve_follow_up
from hardwaregpt.conversation.session import (
    ConversationSessionStore,
    SessionNotFoundError,
)
from hardwaregpt.conversation.topics import update_topic_history
from hardwaregpt.normalization.normalizer import sanitize_hardware_string
from hardwaregpt.security.audit_log import sanitize_audit_text


class ConversationManager:
    """Thread-safe coordinator binding session memory cleanly to Phase 6 AI orchestration."""

    def __init__(
        self,
        *,
        orchestrator: HardwareAssistantOrchestrator | None = None,
        store: ConversationSessionStore | None = None,
        config: ConversationConfig | None = None,
        orchestration_config: OrchestrationConfig | None = None,
    ) -> None:
        self._config = config or ConversationConfig()
        self._store = store or ConversationSessionStore(config=self._config)
        self._orch_config = orchestration_config or OrchestrationConfig()
        self._orchestrator = orchestrator or HardwareAssistantOrchestrator(
            config=self._orch_config,
        )

    @property
    def store(self) -> ConversationSessionStore:
        return self._store

    def start_session(self) -> str:
        return self._store.create_session()

    def reset_session(self, session_id: str) -> None:
        self._store.reset_session(session_id)

    def end_session(self, session_id: str) -> None:
        self._store.close_session(session_id)

    def get_context_view(self, session_id: str) -> SessionContextView:
        return self._store.get_sanitized_context_view(session_id)

    def handle_turn(self, session_id: str, raw_question: object) -> ChatTurnResponse:
        """Process one conversational turn atomically within shared overall deadline."""
        started = time.monotonic()
        deadline = started + self._orch_config.overall_deadline_s

        def _rem_s() -> float:
            return deadline - time.monotonic()

        def _wall_ms() -> float:
            return round((time.monotonic() - started) * 1000.0, 3)

        if not isinstance(raw_question, str) or not raw_question.strip():
            return ChatTurnResponse(
                answer_status="error",
                answer_text="Please enter a non-empty hardware question or /help.",
                resolved_topic="ambiguous",
                resolution_kind="ambiguous",
                session_turn_index=0,
                total_wall_ms=_wall_ms(),
            )

        try:
            sess, state_snapshot, reserved_epoch = self._store.begin_turn_reservation(
                session_id,
                acquire_timeout_s=min(2.0, max(0.05, _rem_s())),
            )
        except (SessionNotFoundError, TimeoutError) as exc:
            return ChatTurnResponse(
                answer_status="error",
                answer_text=f"Session error: {exc}",
                resolved_topic="ambiguous",
                resolution_kind="ambiguous",
                session_turn_index=0,
                total_wall_ms=_wall_ms(),
            )

        committed = False
        state_update_ms = 0.0
        try:
            last_comps = (
                state_snapshot.turns[-1].inspected_components
                if state_snapshot.turns
                else ()
            )
            resolved: ResolvedFollowUp = resolve_follow_up(
                raw_question,
                active_topic=state_snapshot.active_topic,
                last_inspected_components=last_comps,
                pending_clarification=state_snapshot.pending_clarification,
                clarification_ttl_seconds=self._config.clarification_ttl_seconds,
            )
            next_turn_idx = state_snapshot.turn_counter + 1
            now_utc = datetime.now(timezone.utc)

            # 1. Refusal: never updates trusted topic or history!
            if resolved.should_refuse:
                return ChatTurnResponse(
                    answer_status="refused",
                    answer_text=f"Refused: {resolved.refusal_reason}",
                    resolved_topic="ambiguous",
                    resolution_kind="refusal",
                    recent_topics=state_snapshot.recent_topics,
                    limitations=(
                        "No OS commands, privilege escalation, or policy overrides are permitted across turns.",
                    ),
                    session_turn_index=state_snapshot.turn_counter,
                    state_committed=False,
                    total_wall_ms=_wall_ms(),
                    resolution_latency_ms=resolved.resolution_latency_ms,
                    execution_route="refusal",
                )

            # 2. Dedicated clarification_required state
            if resolved.resolution_kind == "clarification_needed" and resolved.clarification_candidates:
                clar_text = format_clarification_prompt(
                    resolved.clarification_candidates,
                    is_upgrade=resolved.is_upgrade_question,
                )
                pending = PendingClarification(
                    candidates=resolved.clarification_candidates,
                    original_focus=resolved.clarification_focus or "hardware details",
                    is_upgrade_question=resolved.is_upgrade_question,
                    created_turn=next_turn_idx,
                    created_mono=time.monotonic(),
                )
                new_state = state_snapshot.model_copy(
                    update={
                        "last_activity_utc": now_utc,
                        "pending_clarification": pending,
                        "last_answer_status": "clarification_required",
                    }
                )
                t0 = time.perf_counter()
                committed = self._store.commit_turn_state(
                    sess,
                    expected_epoch=reserved_epoch,
                    new_state=new_state,
                    deadline_mono=deadline,
                )
                state_update_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return ChatTurnResponse(
                    answer_status="clarification_required",
                    answer_text=clar_text,
                    resolved_topic="ambiguous",
                    resolution_kind="clarification_needed",
                    recent_topics=state_snapshot.recent_topics,
                    clarification_candidates=resolved.clarification_candidates,
                    limitations=("Awaiting user clarification between candidate hardware topics.",),
                    session_turn_index=state_snapshot.turn_counter,
                    state_committed=committed,
                    total_wall_ms=_wall_ms(),
                    resolution_latency_ms=resolved.resolution_latency_ms,
                    state_update_latency_ms=state_update_ms,
                    execution_route="clarification",
                )

            # 3. Historical recall (served explicitly from preserved session observations without refreshing timestamp)
            if resolved.is_historical_query:
                found, hist_text, hist_facts, hist_limits = format_historical_recall_answer(
                    target_components=resolved.target_components,
                    requested_turn_index=resolved.requested_turn_index,
                    retained_turns=state_snapshot.turns,
                    historical_by_component=state_snapshot.historical_by_component,
                )
                status = "answered" if found else "unavailable"
                hist_ts = hist_facts[0].observation_timestamp if hist_facts else None
                hist_scopes = tuple(dict.fromkeys(f.scope for f in hist_facts if f.scope != "unknown"))
                return ChatTurnResponse(
                    answer_status=status,
                    answer_text=hist_text,
                    resolved_topic=resolved.resolved_topic,
                    resolution_kind="historical_recall",
                    recent_topics=state_snapshot.recent_topics,
                    verified_facts=hist_facts,
                    hardware_scopes=hist_scopes,
                    limitations=hist_limits,
                    is_historical_response=True,
                    historical_timestamp_utc=hist_ts,
                    session_turn_index=state_snapshot.turn_counter,
                    state_committed=False,
                    total_wall_ms=_wall_ms(),
                    resolution_latency_ms=resolved.resolution_latency_ms,
                    execution_route="historical",
                )

            # 3b. Unresolvable ambiguous / dangling pronoun query (e.g. post-reset "it") -> ask to clarify cleanly without guessing or calling tools
            if resolved.resolution_kind == "ambiguous" and not resolved.target_components:
                return ChatTurnResponse(
                    answer_status="unavailable",
                    answer_text=(
                        "No active hardware topic could be resolved for that question. "
                        "Please clarify which hardware component you want inspected "
                        "(CPU, RAM, storage, GPU, motherboard, BIOS, or WSL environment)."
                    ),
                    resolved_topic="ambiguous",
                    resolution_kind="ambiguous",
                    recent_topics=state_snapshot.recent_topics,
                    limitations=("Ambiguous reference or empty session context; no hardware tools executed.",),
                    session_turn_index=state_snapshot.turn_counter,
                    state_committed=False,
                    total_wall_ms=_wall_ms(),
                    resolution_latency_ms=resolved.resolution_latency_ms,
                    execution_route="clarification",
                )

            # 4. Live hardware / general-tech turn routed cleanly through Phase 6 orchestrator
            if _rem_s() <= 0.1:
                return ChatTurnResponse(
                    answer_status="error",
                    answer_text="Request deadline expired before orchestration.",
                    resolved_topic=resolved.resolved_topic,
                    resolution_kind=resolved.resolution_kind,
                    recent_topics=state_snapshot.recent_topics,
                    session_turn_index=state_snapshot.turn_counter,
                    total_wall_ms=_wall_ms(),
                    resolution_latency_ms=resolved.resolution_latency_ms,
                )

            ctx_text, ctx_tokens = build_compact_conversation_context(
                resolved=resolved,
                active_topic=state_snapshot.active_topic,
                recent_topics=state_snapshot.recent_topics,
                max_tokens=self._config.max_llm_context_tokens,
            )

            # Build explicit validated QuestionIntent hint when follow-up resolved to concrete topic(s)
            intent_hint: QuestionIntent | None = None
            if resolved.resolution_kind in (
                "pronoun_followup",
                "upgrade_followup",
                "clarification_answer",
                "topic_switch",
                "explicit",
                "general_technical",
            ):
                intent_hint = QuestionIntent(
                    sanitized_question=resolved.sanitized_question,
                    is_refusal=False,
                    refusal_reason=None,
                    topics=resolved.target_components,
                    is_upgrade_question=resolved.is_upgrade_question,
                    is_general_tech_candidate=resolved.is_general_tech,
                    is_ambiguous_candidate=(resolved.resolved_topic == "ambiguous"),
                )

            ask_env = self._orchestrator.ask(
                resolved.sanitized_question,
                pre_resolved_intent=intent_hint,
                conversation_context_text=ctx_text,
                remaining_budget_s=max(0.1, _rem_s()),
            )

            # 5. Atomic validated state update (never commits on error/refused/deadline-exceeded!)
            if ask_env.answer_status in ("answered", "partial", "unavailable"):
                # Deduplicate inspected components from verified facts produced this turn
                inspected_comps = tuple(
                    dict.fromkeys(f.component for f in ask_env.verified_facts)
                )
                effective_topic = (
                    resolved.resolved_topic
                    if resolved.resolved_topic != "ambiguous"
                    else (
                        inspected_comps[0]
                        if len(inspected_comps) == 1
                        else ("multi_topic" if len(inspected_comps) > 1 else "ambiguous")
                    )
                )
                next_active, next_recent = update_topic_history(
                    current_active=state_snapshot.active_topic,
                    recent_topics=state_snapshot.recent_topics,
                    new_topic=effective_topic,
                    turn_status=ask_env.answer_status,
                )
                q_sum = sanitize_audit_text(sanitize_hardware_string(resolved.sanitized_question, max_len=256), max_len=256) or "<empty>"
                a_sum = sanitize_audit_text(sanitize_hardware_string(ask_env.answer_text.splitlines()[0], max_len=320), max_len=320) or ask_env.answer_status
                turn_rec = ConversationTurn(
                    turn_index=next_turn_idx,
                    question_summary=q_sum,
                    resolved_topic=effective_topic,
                    inspected_components=inspected_comps,
                    answer_status=ask_env.answer_status,
                    answer_summary=a_sum,
                    fact_ids=tuple(f.fact_id for f in ask_env.verified_facts[:32]),
                    hardware_scopes=ask_env.hardware_scopes,
                    observed_at_utc=ask_env.generated_at_utc,
                    limitations=ask_env.limitations[:8],
                )
                new_hist_recs = build_historical_records_from_facts(
                    ask_env.verified_facts,
                    turn_index=next_turn_idx,
                    fallback_limitations=ask_env.limitations,
                )
                merged_hist = dict(state_snapshot.historical_by_component)
                merged_hist.update(new_hist_recs)

                # Clear pending clarification when resolved cleanly or superseded
                new_state = state_snapshot.model_copy(
                    update={
                        "last_activity_utc": now_utc,
                        "turn_counter": next_turn_idx,
                        "active_topic": next_active,
                        "recent_topics": next_recent,
                        "last_answer_status": ask_env.answer_status,
                        "pending_clarification": None,
                        "turns": (*state_snapshot.turns, turn_rec),
                        "historical_by_component": merged_hist,
                    }
                )
                t0 = time.perf_counter()
                committed = self._store.commit_turn_state(
                    sess,
                    expected_epoch=reserved_epoch,
                    new_state=new_state,
                    deadline_mono=deadline,
                )
                state_update_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            else:
                effective_topic = resolved.resolved_topic
                next_recent = state_snapshot.recent_topics

            return ChatTurnResponse(
                answer_status=ask_env.answer_status,
                answer_text=ask_env.answer_text,
                resolved_topic=effective_topic,
                resolution_kind=resolved.resolution_kind,
                recent_topics=next_recent,
                verified_facts=ask_env.verified_facts,
                hardware_scopes=ask_env.hardware_scopes,
                limitations=ask_env.limitations,
                warnings=ask_env.warnings,
                ask_envelope=ask_env,
                session_turn_index=next_turn_idx if committed else state_snapshot.turn_counter,
                state_committed=committed,
                total_wall_ms=_wall_ms(),
                resolution_latency_ms=resolved.resolution_latency_ms,
                state_update_latency_ms=state_update_ms,
                conversation_context_tokens=ctx_tokens,
                execution_route=ask_env.orchestration_metrics.execution_route,
                presentation=ask_env.presentation,
            )
        finally:
            self._store.end_turn_reservation(sess)
