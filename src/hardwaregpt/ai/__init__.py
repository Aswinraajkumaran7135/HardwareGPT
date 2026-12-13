"""HardwareGPT Phase 6 AI function calling, orchestration, and evidence-grounded answers."""

from hardwaregpt.ai.config import OrchestrationConfig, parse_bounded_keep_alive
from hardwaregpt.ai.grounding import (
    QuestionIntent,
    inspect_question_intent,
    merge_evidence_facts,
    normalize_tool_outputs,
    sanitize_user_question,
    select_relevant_fact_ids,
    validate_and_render_answer,
)
from hardwaregpt.ai.models import (
    AI_ANSWER_SCHEMA_VERSION,
    AskAnswerStatus,
    AskResponseEnvelope,
    GroundedAnswerPlan,
    OrchestrationMetrics,
    ToolExecutionSummary,
    VerifiedFactCitation,
)
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.ai.tool_schemas import (
    ApprovedToolInvocation,
    RejectedToolProposal,
    ToolBatchValidationResult,
    build_native_tool_schemas,
    validate_tool_call_batch,
)

__all__ = [
    "AI_ANSWER_SCHEMA_VERSION",
    "ApprovedToolInvocation",
    "AskAnswerStatus",
    "AskResponseEnvelope",
    "GroundedAnswerPlan",
    "HardwareAssistantOrchestrator",
    "OrchestrationConfig",
    "OrchestrationMetrics",
    "QuestionIntent",
    "RejectedToolProposal",
    "ToolBatchValidationResult",
    "ToolExecutionSummary",
    "VerifiedFactCitation",
    "build_native_tool_schemas",
    "inspect_question_intent",
    "merge_evidence_facts",
    "normalize_tool_outputs",
    "parse_bounded_keep_alive",
    "sanitize_user_question",
    "select_relevant_fact_ids",
    "validate_and_render_answer",
    "validate_tool_call_batch",
]
