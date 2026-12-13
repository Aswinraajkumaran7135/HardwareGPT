"""Local Ollama LLM integration layer for HardwareGPT (Phase 5)."""

from hardwaregpt.llm.benchmark import (
    BenchmarkCaseResult,
    BenchmarkReport,
    ToolProbeCaseResult,
    run_benchmark_suite,
    run_tool_calling_probe,
)
from hardwaregpt.llm.client import (
    APPROVED_OLLAMA_ROUTES,
    OllamaClient,
    OllamaClientError,
    OllamaConcurrencyError,
    OllamaResponseLimitError,
    OllamaSecurityError,
    OllamaTimeoutError,
    OllamaUnavailableError,
    parse_strict_json_bytes,
)
from hardwaregpt.llm.config import (
    APPROVED_LOOPBACK_HOST,
    APPROVED_OLLAMA_PORT,
    LLMConfig,
    validate_local_ollama_endpoint,
)
from hardwaregpt.llm.context_budget import (
    BudgetAccuracyReport,
    BudgetedContextResult,
    ConservativeTokenEstimator,
    ContextBudgetError,
    TokenEstimator,
    evaluate_budget_accuracy,
    prepare_budgeted_context,
)
from hardwaregpt.llm.models import (
    DEFAULT_UNTRUSTED_MODEL_NOTICE,
    InferenceMetrics,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ModelInformation,
    ToolCallProposal,
)
from hardwaregpt.llm.prompts import HARDWAREGPT_SYSTEM_PROMPT, build_hardware_chat_messages

__all__ = [
    "APPROVED_LOOPBACK_HOST",
    "APPROVED_OLLAMA_PORT",
    "APPROVED_OLLAMA_ROUTES",
    "BenchmarkCaseResult",
    "BenchmarkReport",
    "BudgetAccuracyReport",
    "BudgetedContextResult",
    "ConservativeTokenEstimator",
    "ContextBudgetError",
    "DEFAULT_UNTRUSTED_MODEL_NOTICE",
    "HARDWAREGPT_SYSTEM_PROMPT",
    "InferenceMetrics",
    "LLMConfig",
    "LLMError",
    "LLMMessage",
    "LLMRequest",
    "LLMResponse",
    "ModelInformation",
    "OllamaClient",
    "OllamaClientError",
    "OllamaConcurrencyError",
    "OllamaResponseLimitError",
    "OllamaSecurityError",
    "OllamaTimeoutError",
    "OllamaUnavailableError",
    "TokenEstimator",
    "ToolCallProposal",
    "build_hardware_chat_messages",
    "evaluate_budget_accuracy",
    "parse_strict_json_bytes",
    "prepare_budgeted_context",
    "run_benchmark_suite",
    "run_tool_calling_probe",
    "validate_local_ollama_endpoint",
]
