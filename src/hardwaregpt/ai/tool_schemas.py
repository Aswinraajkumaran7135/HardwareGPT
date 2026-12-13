"""Native Ollama tool-schema derivation and batch validation against TOOL_REGISTRY."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from hardwaregpt.llm.models import ToolCallProposal
from hardwaregpt.tools.dispatcher import MAX_DISPATCH_PAYLOAD_BYTES, _check_depth_and_size, _contains_policy_override_attempt
from hardwaregpt.tools.registry import TOOL_REGISTRY

_SNAPSHOT_SUBSUMED_TOOLS = frozenset(
    {
        "get_environment_info",
        "get_cpu_info",
        "get_memory_info",
        "get_memory_hardware_info",
        "get_storage_info",
        "get_gpu_info",
        "get_motherboard_info",
        "get_bios_info",
    }
)


def _strip_schema_titles(node: Any) -> Any:
    """Produce a compact JSON Schema compatible with Ollama's function parameter schema."""
    if isinstance(node, dict):
        return {
            k: _strip_schema_titles(v)
            for k, v in node.items()
            if k != "title"
        }
    if isinstance(node, list):
        return [_strip_schema_titles(item) for item in node]
    return node


def build_native_tool_schemas(*, exclude_tools: frozenset[str] = frozenset()) -> tuple[dict[str, Any], ...]:
    """Derive Ollama native `/api/chat` tool schemas directly from TOOL_REGISTRY."""
    schemas: list[dict[str, Any]] = []
    for tool_id, tool_def in TOOL_REGISTRY.items():
        if tool_id in exclude_tools:
            continue
        raw_schema = tool_def.input_model.model_json_schema()
        compact_params = _strip_schema_titles(raw_schema)
        if not isinstance(compact_params, dict):
            compact_params = {"type": "object", "properties": {}, "additionalProperties": False}
        # Enforce strict no-unexpected-fields in advertised JSON schema too.
        compact_params.setdefault("type", "object")
        compact_params.setdefault("properties", {})
        compact_params["additionalProperties"] = False
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool_def.tool_id,
                    "description": tool_def.description[:140],
                    "parameters": compact_params,
                },
            }
        )
    return tuple(schemas)


@dataclass(frozen=True)
class ApprovedToolInvocation:
    """Validated, canonicalized approved tool invocation ready for ToolDispatcher."""

    tool_id: str
    arguments: dict[str, Any]
    canonical_key: str


@dataclass(frozen=True)
class RejectedToolProposal:
    """Metadata describing why an untrusted LLM tool proposal was rejected or skipped."""

    tool_id: str
    code: str
    reason: str
    was_deduplicated: bool = False


@dataclass(frozen=True)
class ToolBatchValidationResult:
    """Outcome of validating an entire batch before executing any tool."""

    approved: tuple[ApprovedToolInvocation, ...]
    rejected: tuple[RejectedToolProposal, ...]
    proposals_count: int
    deduplicated_count: int


def _canonical_key(tool_id: str, args: dict[str, Any]) -> str:
    return f"{tool_id}:{json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(',', ':'))}"


def validate_tool_call_batch(
    proposals: tuple[ToolCallProposal, ...] | list[ToolCallProposal],
    *,
    already_executed_keys: set[str],
    already_executed_tools: set[str],
    proposals_used_so_far: int,
    max_total_proposals: int,
    executions_used_so_far: int,
    max_total_executions: int,
) -> ToolBatchValidationResult:
    """Validate every proposed tool call BEFORE executing any call in the batch.

    Enforces:
    - Total proposal cap across rounds (including invalid and duplicate proposals).
    - Separate total actual execution cap.
    - Immutable membership in TOOL_REGISTRY.
    - Argument size, depth, policy-override rejection, and Pydantic extra='forbid'.
    - include_limitations=True enforcement for AI snapshot requests.
    - Intra-batch and cross-round deduplication and snapshot overlap avoidance.
    """
    approved: list[ApprovedToolInvocation] = []
    rejected: list[RejectedToolProposal] = []
    batch_seen_keys: set[str] = set()
    batch_tools: set[str] = set()
    dedup_count = 0

    proposals_count = len(proposals)
    has_snapshot_planned = ("get_hardware_snapshot" in already_executed_tools)

    # Pre-scan valid get_hardware_snapshot in batch to avoid running overlapping sub-tools too.
    valid_snapshot_in_batch = any(
        isinstance(prop.name, str) and prop.name.strip() == "get_hardware_snapshot"
        for prop in proposals
    )

    current_proposals_total = proposals_used_so_far
    current_executions_total = executions_used_so_far

    for prop in proposals:
        raw_name = prop.name.strip() if isinstance(prop.name, str) else ""
        current_proposals_total += 1
        if current_proposals_total > max_total_proposals:
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name or "<empty>",
                    code="ToolProposalLimitExceeded",
                    reason=f"Exceeded maximum tool proposal limit ({max_total_proposals}).",
                )
            )
            continue

        if raw_name not in TOOL_REGISTRY:
            rejected.append(
                RejectedToolProposal(
                    tool_id="<unregistered_tool>",
                    code="UnknownTool",
                    reason="Tool name is not in approved TOOL_REGISTRY.",
                )
            )
            continue

        tool_def = TOOL_REGISTRY[raw_name]
        raw_args = dict(prop.arguments) if isinstance(prop.arguments, dict) else None
        if raw_args is None:
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="InvalidArgumentsType",
                    reason="Tool arguments must be a JSON object.",
                )
            )
            continue

        try:
            arg_bytes = len(json.dumps(raw_args, ensure_ascii=False).encode("utf-8"))
            if arg_bytes > MAX_DISPATCH_PAYLOAD_BYTES:
                raise ValueError(f"Tool arguments exceed {MAX_DISPATCH_PAYLOAD_BYTES} bytes.")
            _check_depth_and_size(raw_args)
        except (TypeError, ValueError) as exc:
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="PayloadTooLarge",
                    reason=str(exc),
                )
            )
            continue

        if _contains_policy_override_attempt(raw_args) is not None:
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="SecurityPolicyViolation",
                    reason="Tool arguments attempted to override command, path, or security policy.",
                )
            )
            continue

        try:
            validated_model = tool_def.input_model.model_validate(raw_args)
        except ValidationError:
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="ValidationError",
                    reason="Tool arguments failed strict schema validation.",
                )
            )
            continue

        normalized_args = validated_model.model_dump()
        if raw_name == "get_hardware_snapshot":
            # Mandatory refinement #3: enforce include_limitations=True on all AI snapshot requests.
            normalized_args["include_limitations"] = True

        key = _canonical_key(raw_name, normalized_args)
        if key in already_executed_keys or key in batch_seen_keys:
            dedup_count += 1
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="DuplicateToolCall",
                    reason="Duplicate tool invocation skipped.",
                    was_deduplicated=True,
                )
            )
            continue

        # Skip redundant component inspections when get_hardware_snapshot already covers them
        if raw_name in _SNAPSHOT_SUBSUMED_TOOLS and (has_snapshot_planned or valid_snapshot_in_batch):
            dedup_count += 1
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="SubsumedBySnapshot",
                    reason="Component inspection already covered by get_hardware_snapshot.",
                    was_deduplicated=True,
                )
            )
            continue

        if raw_name == "get_hardware_snapshot" and (already_executed_tools & _SNAPSHOT_SUBSUMED_TOOLS) and current_executions_total >= max_total_executions - 1:
            # Fine if budget allows, otherwise bounded cleanly below.
            pass

        if current_executions_total + 1 > max_total_executions:
            rejected.append(
                RejectedToolProposal(
                    tool_id=raw_name,
                    code="ToolExecutionLimitExceeded",
                    reason=f"Exceeded maximum approved tool executions ({max_total_executions}).",
                )
            )
            continue

        batch_seen_keys.add(key)
        batch_tools.add(raw_name)
        current_executions_total += 1
        approved.append(
            ApprovedToolInvocation(
                tool_id=raw_name,
                arguments=normalized_args,
                canonical_key=key,
            )
        )

    return ToolBatchValidationResult(
        approved=tuple(approved),
        rejected=tuple(rejected),
        proposals_count=proposals_count,
        deduplicated_count=dedup_count,
    )
