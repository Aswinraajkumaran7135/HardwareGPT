"""Canonical Phase 7 hardware topic ontology and deterministic topic transitions."""

from __future__ import annotations

from collections.abc import Sequence

from hardwaregpt.conversation.models import ConversationTopic, ConversationTurnStatus
from hardwaregpt.normalization.evidence import HardwareComponentName

ALL_HARDWARE_TOPICS: frozenset[HardwareComponentName] = frozenset(
    {
        "cpu",
        "memory",
        "memory_hardware",
        "storage",
        "gpu",
        "motherboard",
        "bios",
        "environment",
    }
)

TOPIC_DISPLAY_LABELS: dict[str, str] = {
    "cpu": "CPU",
    "memory": "guest/system RAM",
    "memory_hardware": "physical RAM hardware",
    "storage": "storage/filesystems",
    "gpu": "GPU/display adapter",
    "motherboard": "motherboard/baseboard",
    "bios": "BIOS/UEFI firmware",
    "environment": "WSL/Linux environment",
}


def classify_resolved_topic(
    target_components: Sequence[HardwareComponentName],
    *,
    is_general_tech: bool = False,
) -> ConversationTopic:
    """Map target hardware components into the canonical ConversationTopic ontology."""
    if is_general_tech and not target_components:
        return "general_technical"
    unique = list(dict.fromkeys(target_components))
    if not unique:
        return "ambiguous"
    if len(unique) == 1:
        return unique[0]
    # Upgrade questions pairing memory_hardware + motherboard map cleanly to memory_hardware focus
    if set(unique) <= {"memory_hardware", "motherboard"} and "memory_hardware" in unique:
        return "memory_hardware"
    if set(unique) == {"memory", "memory_hardware"}:
        return "memory_hardware"
    return "multi_topic"


def update_topic_history(
    *,
    current_active: ConversationTopic | None,
    recent_topics: Sequence[ConversationTopic],
    new_topic: ConversationTopic,
    turn_status: ConversationTurnStatus,
    max_recent: int = 5,
) -> tuple[ConversationTopic | None, tuple[ConversationTopic, ...]]:
    """Advance active/recent topic state only after non-refused, non-error, non-clarification turns.

    Refused, failed, and unresolved ambiguous turns must never poison active topic state.
    """
    if turn_status in ("refused", "error", "clarification_required"):
        return current_active, tuple(recent_topics)
    if new_topic == "ambiguous":
        return current_active, tuple(recent_topics)

    updated_recent: list[ConversationTopic] = [new_topic]
    for item in recent_topics:
        if item != new_topic and item != "ambiguous":
            updated_recent.append(item)
    return new_topic, tuple(updated_recent[:max_recent])
