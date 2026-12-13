"""Strict tool registry and deterministic dispatcher for HardwareGPT."""

from hardwaregpt.tools.dispatcher import (
    MAX_DISPATCH_PAYLOAD_BYTES,
    ToolDispatchEnvelope,
    ToolDispatcher,
    ToolDispatchResponse,
    ToolErrorDetail,
)
from hardwaregpt.tools.registry import (
    TOOL_REGISTRY,
    HardwareSnapshotToolInput,
    NoArgsToolInput,
    ToolAvailabilityInfo,
    ToolDefinition,
    get_tool_catalog,
)

__all__ = [
    "HardwareSnapshotToolInput",
    "MAX_DISPATCH_PAYLOAD_BYTES",
    "NoArgsToolInput",
    "TOOL_REGISTRY",
    "ToolAvailabilityInfo",
    "ToolDefinition",
    "ToolDispatchEnvelope",
    "ToolDispatchResponse",
    "ToolDispatcher",
    "ToolErrorDetail",
    "get_tool_catalog",
]
