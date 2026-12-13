"""Conservative context budgeting and compact evidence preparation (Phase 5)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import LLMMessage
from hardwaregpt.llm.prompts import HARDWAREGPT_SYSTEM_PROMPT, build_hardware_chat_messages
from hardwaregpt.normalization.evidence import EvidenceFact

MESSAGE_TEMPLATE_OVERHEAD_TOKENS: int = 16
CHAT_FRAMING_OVERHEAD_TOKENS: int = 32
DEFAULT_MAX_USER_INPUT_BYTES: int = 4096

_ALPHA_RUN_RE = re.compile(r"[A-Za-z]+")
_DIGIT_RUN_RE = re.compile(r"[0-9]+")
_SPACE_RUN_RE = re.compile(r"\s+")


class ContextBudgetError(ValueError):
    """Raised when context limits cannot be established or input exceeds safe budget."""


class TokenEstimator(Protocol):
    """Protocol allowing pluggable exact tokenizers when available."""

    def count_tokens(self, text: str) -> int: ...


class ConservativeTokenEstimator:
    """Worst-case conservative token estimator for JSON, numbers, code, and Unicode.

    Explicitly avoids optimistic ``chars / 3.5`` heuristics that undercount
    JSON punctuation, numeric runs, and multi-byte Unicode sequences.
    """

    def __init__(self, safety_multiplier: float = 1.15) -> None:
        if safety_multiplier < 1.0 or safety_multiplier > 2.0:
            raise ValueError("safety_multiplier must be in [1.0, 2.0].")
        self._safety_multiplier = safety_multiplier

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0

        raw_tokens = 0
        pos = 0
        length = len(text)
        while pos < length:
            ch = text[pos]
            if ord(ch) > 127:
                # Non-ASCII / multi-byte Unicode: byte-level BPE frequently uses 1-3 tokens/char.
                utf8_len = len(ch.encode("utf-8"))
                raw_tokens += max(2, math.ceil(utf8_len * 1.5))
                pos += 1
                continue

            m_alpha = _ALPHA_RUN_RE.match(text, pos)
            if m_alpha:
                run_len = len(m_alpha.group(0))
                raw_tokens += math.ceil(run_len / 3)
                pos = m_alpha.end()
                continue

            m_digit = _DIGIT_RUN_RE.match(text, pos)
            if m_digit:
                run_len = len(m_digit.group(0))
                raw_tokens += math.ceil(run_len / 2)
                pos = m_digit.end()
                continue

            m_space = _SPACE_RUN_RE.match(text, pos)
            if m_space:
                raw_tokens += 1
                pos = m_space.end()
                continue

            # JSON punctuation, quotes, braces, colons, or code operators: 1 token each.
            raw_tokens += 1
            pos += 1

        return math.ceil(raw_tokens * self._safety_multiplier)


class BudgetedContextResult(BaseModel):
    """Result of preparing role-separated, token- and byte-budgeted LLM messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[LLMMessage, ...]
    included_fact_ids: tuple[str, ...]
    omitted_fact_ids: tuple[str, ...]
    preserved_limitations: tuple[str, ...]
    estimated_prompt_tokens: int
    reserved_output_tokens: int
    num_ctx: int
    remaining_token_headroom: int
    payload_utf8_bytes: int
    truncated: bool


class BudgetAccuracyReport(BaseModel):
    """Comparison between pre-request estimate and Ollama's reported prompt_eval_count."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimated_prompt_tokens: int
    reported_prompt_eval_count: int | None
    delta_tokens: int | None
    estimator_was_conservative: bool | None


def _compact_fact_dict(fact: EvidenceFact) -> dict[str, object]:
    record: dict[str, object] = {
        "fact_id": fact.fact_id,
        "component": fact.component,
        "attribute": fact.attribute,
        "value": fact.value,
        "unit": fact.unit,
        "kind": fact.fact_kind,
        "scope": fact.scope,
        "status": fact.availability_status,
        "source": fact.source,
    }
    if fact.derived_from:
        record["derived_from"] = list(fact.derived_from)
    if fact.conflict_details:
        record["conflicts"] = list(fact.conflict_details)
    return record


def _collect_dependency_closure(
    fact: EvidenceFact,
    by_id: dict[str, EvidenceFact],
) -> list[EvidenceFact]:
    """Return [parents..., fact] preserving derived_from dependencies."""
    ordered: list[EvidenceFact] = []
    seen: set[str] = set()

    def _visit(fid: str) -> None:
        if fid in seen or fid not in by_id:
            return
        seen.add(fid)
        target = by_id[fid]
        for dep in target.derived_from:
            _visit(dep)
        ordered.append(target)

    _visit(fact.fact_id)
    return ordered


def _fact_priority_key(fact: EvidenceFact) -> tuple[int, str]:
    order = {
        "environment": 0,
        "cpu": 1,
        "memory": 2,
        "gpu": 3,
        "memory_hardware": 4,
        "motherboard": 5,
        "bios": 6,
        "storage": 7,
    }
    return (order.get(fact.component, 9), fact.fact_id)


def prepare_budgeted_context(
    user_query: str,
    *,
    evidence: Sequence[EvidenceFact] = (),
    limitations: Sequence[str] = (),
    config: LLMConfig | None = None,
    context_limit_tokens: int | None = None,
    estimator: TokenEstimator | None = None,
    system_prompt: str = HARDWAREGPT_SYSTEM_PROMPT,
    max_user_bytes: int = DEFAULT_MAX_USER_INPUT_BYTES,
) -> BudgetedContextResult:
    """Budget system prompt, user query, compact evidence, and output tokens safely."""
    active_config = config or LLMConfig()
    num_ctx = context_limit_tokens if context_limit_tokens is not None else active_config.num_ctx
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
        raise ContextBudgetError("Context limit (num_ctx) must be a positive integer.")

    reserved_output = active_config.num_predict
    if reserved_output >= num_ctx:
        raise ContextBudgetError(
            f"Reserved output tokens ({reserved_output}) must be smaller than num_ctx ({num_ctx})."
        )

    clean_query = user_query.strip()
    if not clean_query:
        raise ContextBudgetError("User query cannot be empty.")
    if len(clean_query.encode("utf-8")) > max_user_bytes:
        raise ContextBudgetError(
            f"User query exceeded maximum {max_user_bytes} UTF-8 bytes."
        )

    counter = estimator or ConservativeTokenEstimator()
    base_messages = build_hardware_chat_messages(
        clean_query,
        evidence_payload_text=None,
        system_prompt=system_prompt,
    )
    base_tokens = (
        CHAT_FRAMING_OVERHEAD_TOKENS
        + sum(MESSAGE_TEMPLATE_OVERHEAD_TOKENS + counter.count_tokens(m.content) for m in base_messages)
    )
    if base_tokens + reserved_output > num_ctx:
        raise ContextBudgetError(
            f"System prompt + user query ({base_tokens} est. tokens) plus reserved output "
            f"({reserved_output}) exceeds num_ctx ({num_ctx})."
        )

    # Deduplicate essential limitations (component limitations + passed limitations).
    essential_limits: list[str] = []
    for lim in limitations:
        if lim and lim not in essential_limits:
            essential_limits.append(lim)
    for fact in evidence:
        for lim in fact.limitations:
            if lim and lim not in essential_limits:
                essential_limits.append(lim)

    # Reserve half of request byte budget for JSON framing/messages overhead.
    max_evidence_bytes = max(1024, active_config.max_request_bytes // 2)

    by_id = {f.fact_id: f for f in evidence}
    sorted_facts = sorted(evidence, key=_fact_priority_key)

    selected_facts: list[EvidenceFact] = []
    selected_ids: set[str] = set()
    omitted_ids: list[str] = []

    def _render_payload(facts_list: Sequence[EvidenceFact], limits_list: Sequence[str]) -> str:
        payload = {
            "limitations": list(limits_list),
            "facts": [_compact_fact_dict(f) for f in facts_list],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # First verify essential limitations fit alongside base prompt.
    preserved_limits = list(essential_limits)
    while preserved_limits:
        test_text = _render_payload([], preserved_limits)
        test_msgs = build_hardware_chat_messages(
            clean_query,
            evidence_payload_text=test_text,
            system_prompt=system_prompt,
        )
        est = CHAT_FRAMING_OVERHEAD_TOKENS + sum(
            MESSAGE_TEMPLATE_OVERHEAD_TOKENS + counter.count_tokens(m.content) for m in test_msgs
        )
        if est + reserved_output <= num_ctx and len(test_text.encode("utf-8")) <= max_evidence_bytes:
            break
        if len(preserved_limits) == 1:
            raise ContextBudgetError(
                "Essential hardware scope limitations cannot fit within remaining context budget."
            )
        preserved_limits.pop()

    # Add facts along with their full derived_from dependency closure.
    for fact in sorted_facts:
        if fact.fact_id in selected_ids:
            continue
        closure = [f for f in _collect_dependency_closure(fact, by_id) if f.fact_id not in selected_ids]
        candidate_facts = selected_facts + closure
        candidate_text = _render_payload(candidate_facts, preserved_limits)
        if len(candidate_text.encode("utf-8")) > max_evidence_bytes:
            omitted_ids.append(fact.fact_id)
            continue

        candidate_msgs = build_hardware_chat_messages(
            clean_query,
            evidence_payload_text=candidate_text,
            system_prompt=system_prompt,
        )
        candidate_tokens = CHAT_FRAMING_OVERHEAD_TOKENS + sum(
            MESSAGE_TEMPLATE_OVERHEAD_TOKENS + counter.count_tokens(m.content)
            for m in candidate_msgs
        )
        if candidate_tokens + reserved_output > num_ctx:
            omitted_ids.append(fact.fact_id)
            continue

        selected_facts = candidate_facts
        selected_ids.update(f.fact_id for f in closure)

    final_evidence_text = (
        _render_payload(selected_facts, preserved_limits)
        if (selected_facts or preserved_limits)
        else None
    )
    final_messages = build_hardware_chat_messages(
        clean_query,
        evidence_payload_text=final_evidence_text,
        system_prompt=system_prompt,
    )
    final_tokens = CHAT_FRAMING_OVERHEAD_TOKENS + sum(
        MESSAGE_TEMPLATE_OVERHEAD_TOKENS + counter.count_tokens(m.content)
        for m in final_messages
    )
    final_utf8_bytes = sum(len(m.content.encode("utf-8")) for m in final_messages)

    return BudgetedContextResult(
        messages=final_messages,
        included_fact_ids=tuple(f.fact_id for f in selected_facts),
        omitted_fact_ids=tuple(fid for fid in omitted_ids if fid not in selected_ids),
        preserved_limitations=tuple(preserved_limits),
        estimated_prompt_tokens=final_tokens,
        reserved_output_tokens=reserved_output,
        num_ctx=num_ctx,
        remaining_token_headroom=num_ctx - (final_tokens + reserved_output),
        payload_utf8_bytes=final_utf8_bytes,
        truncated=bool(omitted_ids) or (len(preserved_limits) < len(essential_limits)),
    )


def evaluate_budget_accuracy(
    estimated_prompt_tokens: int,
    reported_prompt_eval_count: int | None,
) -> BudgetAccuracyReport:
    """Compare pre-request token estimate against Ollama's reported prompt_eval_count."""
    if reported_prompt_eval_count is None:
        return BudgetAccuracyReport(
            estimated_prompt_tokens=estimated_prompt_tokens,
            reported_prompt_eval_count=None,
            delta_tokens=None,
            estimator_was_conservative=None,
        )
    delta = estimated_prompt_tokens - reported_prompt_eval_count
    return BudgetAccuracyReport(
        estimated_prompt_tokens=estimated_prompt_tokens,
        reported_prompt_eval_count=reported_prompt_eval_count,
        delta_tokens=delta,
        estimator_was_conservative=(estimated_prompt_tokens >= reported_prompt_eval_count),
    )


TOOL_FRAMING_OVERHEAD_TOKENS: int = 24


class RequestBudgetReport(BaseModel):
    """Pre-flight token and UTF-8 byte budget verification for native tool-calling turns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimated_prompt_tokens: int
    estimated_tool_schema_tokens: int
    estimated_message_tokens: int
    reserved_output_tokens: int
    num_ctx: int
    remaining_token_headroom: int
    serialized_request_bytes: int
    max_request_bytes: int


def estimate_chat_request_tokens(
    messages: Sequence[LLMMessage],
    *,
    tools: Sequence[dict[str, object]] = (),
    estimator: TokenEstimator | None = None,
) -> tuple[int, int, int, int]:
    """Return (total_tokens, message_tokens, tool_schema_tokens, wire_utf8_bytes)."""
    counter = estimator or ConservativeTokenEstimator()
    msg_tokens = CHAT_FRAMING_OVERHEAD_TOKENS
    wire_msgs: list[dict[str, object]] = []
    for msg in messages:
        msg_tokens += MESSAGE_TEMPLATE_OVERHEAD_TOKENS + counter.count_tokens(msg.content)
        item: dict[str, object] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            tc_text = json.dumps(list(msg.tool_calls), ensure_ascii=False, separators=(",", ":"))
            msg_tokens += counter.count_tokens(tc_text) + 8
            item["tool_calls"] = list(msg.tool_calls)
        if msg.tool_name:
            msg_tokens += counter.count_tokens(msg.tool_name) + 2
            item["tool_name"] = msg.tool_name
        wire_msgs.append(item)

    tool_tokens = 0
    if tools:
        tools_text = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"))
        tool_tokens = TOOL_FRAMING_OVERHEAD_TOKENS + counter.count_tokens(tools_text)

    wire_payload: dict[str, object] = {"messages": wire_msgs}
    if tools:
        wire_payload["tools"] = list(tools)
    wire_bytes = len(json.dumps(wire_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return (msg_tokens + tool_tokens, msg_tokens, tool_tokens, wire_bytes)


def verify_chat_request_budget(
    messages: Sequence[LLMMessage],
    *,
    tools: Sequence[dict[str, object]] = (),
    num_ctx: int,
    reserved_output_tokens: int,
    max_request_bytes: int,
    estimator: TokenEstimator | None = None,
) -> RequestBudgetReport:
    """Validate that messages + native tool schemas + reserved output fit strictly inside budgets."""
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
        raise ContextBudgetError("Context limit (num_ctx) must be a positive integer.")
    if reserved_output_tokens >= num_ctx:
        raise ContextBudgetError(
            f"Reserved output tokens ({reserved_output_tokens}) must be smaller than num_ctx ({num_ctx})."
        )
    total_tokens, msg_tokens, tool_tokens, wire_bytes = estimate_chat_request_tokens(
        messages,
        tools=tools,
        estimator=estimator,
    )
    # Leave ~15% wire overhead for Ollama JSON wrapper keys/options alongside messages+tools.
    effective_wire_limit = max(1024, max_request_bytes - 512)
    if wire_bytes > effective_wire_limit:
        raise ContextBudgetError(
            f"Serialized chat messages and tool schemas ({wire_bytes} UTF-8 bytes) exceed "
            f"safe request limit ({effective_wire_limit} bytes)."
        )
    headroom = num_ctx - (total_tokens + reserved_output_tokens)
    if headroom < 0:
        raise ContextBudgetError(
            f"Estimated prompt tokens ({total_tokens}) plus reserved output ({reserved_output_tokens}) "
            f"exceeds context window ({num_ctx})."
        )
    return RequestBudgetReport(
        estimated_prompt_tokens=total_tokens,
        estimated_tool_schema_tokens=tool_tokens,
        estimated_message_tokens=msg_tokens,
        reserved_output_tokens=reserved_output_tokens,
        num_ctx=num_ctx,
        remaining_token_headroom=headroom,
        serialized_request_bytes=wire_bytes,
        max_request_bytes=max_request_bytes,
    )
