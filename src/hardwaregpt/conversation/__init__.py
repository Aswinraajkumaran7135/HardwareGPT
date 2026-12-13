"""HardwareGPT Phase 7 ephemeral conversation memory and multi-turn management."""

from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.context import (
    build_compact_conversation_context,
    evict_session_state_to_bounds,
)
from hardwaregpt.conversation.freshness import (
    build_historical_records_from_facts,
    build_turn_qualified_citations,
    classify_fact_freshness,
    format_historical_recall_answer,
)
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.conversation.models import (
    ChatTurnResponse,
    ConversationTopic,
    ConversationTurn,
    ConversationTurnStatus,
    FreshnessKind,
    HistoricalObservationRecord,
    PendingClarification,
    ResolutionKind,
    ResolvedFollowUp,
    SessionContextView,
    SessionStateSnapshot,
)
from hardwaregpt.conversation.resolver import format_clarification_prompt, resolve_follow_up
from hardwaregpt.conversation.session import (
    ConversationSessionStore,
    SessionCapacityError,
    SessionNotFoundError,
)
from hardwaregpt.conversation.topics import classify_resolved_topic, update_topic_history

__all__ = [
    "ChatTurnResponse",
    "ConversationConfig",
    "ConversationManager",
    "ConversationSessionStore",
    "ConversationTopic",
    "ConversationTurn",
    "ConversationTurnStatus",
    "FreshnessKind",
    "HistoricalObservationRecord",
    "PendingClarification",
    "ResolutionKind",
    "ResolvedFollowUp",
    "SessionCapacityError",
    "SessionContextView",
    "SessionNotFoundError",
    "SessionStateSnapshot",
    "build_compact_conversation_context",
    "build_historical_records_from_facts",
    "build_turn_qualified_citations",
    "classify_fact_freshness",
    "classify_resolved_topic",
    "evict_session_state_to_bounds",
    "format_clarification_prompt",
    "format_historical_recall_answer",
    "resolve_follow_up",
    "update_topic_history",
]
