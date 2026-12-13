"""Deterministic follow-up, topic-switch, clarification, and historical reference resolver."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from hardwaregpt.ai.grounding import inspect_question_intent, sanitize_user_question
from hardwaregpt.conversation.models import (
    PendingClarification,
    ResolvedFollowUp,
)
from hardwaregpt.conversation.topics import TOPIC_DISPLAY_LABELS, classify_resolved_topic
from hardwaregpt.normalization.evidence import HardwareComponentName

_PRONOUN_OR_ELIDED_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:it|its|it's|that|those|them|this)\b"
    r"|^\s*(?:what\s+about|how\s+many\s+(?:cores|threads|slots)|how\s+much\s+(?:is\s+)?(?:available|free|used|vram|memory)|can\s+i\s+upgrade|what\s+is\s+the\s+version|who\s+makes|what\s+speed)"
    r")"
)
_HISTORICAL_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:what\s+did\s+you\s+(?:report|say|find|observe)|previously\s+reported|earlier\s+(?:in\s+this\s+session|turn|report|observation)|in\s+turn\s+\d+|last\s+turn|first\s+turn|prior\s+turn)\b"
    r")"
)
_TURN_INDEX_RE = re.compile(r"(?i)\bturn\s+(\d+)\b")
_GPU_MEMORY_RE = re.compile(r"(?i)\b(?:gpu|graphics|video|vram|nvidia|cuda)\b.*\b(?:memory|ram|vram)\b|\b(?:vram|video\s+memory|graphics\s+memory)\b")
_GPU_CORES_RE = re.compile(r"(?i)\b(?:gpu|graphics|shader|cuda)\b.*\bcores?\b")
_UPGRADE_RE = re.compile(r"(?i)\b(?:upgrade|add\s+ram|expand\s+ram|more\s+ram|compatible|support\s+\d+\s*(?:gb|gib)|max\s+ram)\b")


def _refine_explicit_topics(
    raw_lower: str,
    orig_topics: Sequence[HardwareComponentName],
) -> tuple[HardwareComponentName, ...]:
    """Disambiguate GPU memory vs system RAM and GPU cores vs CPU cores deterministically."""
    topics = list(orig_topics)
    if _GPU_MEMORY_RE.search(raw_lower):
        if "gpu" not in topics:
            topics.append("gpu")
        if "memory" in topics and not any(k in raw_lower for k in ("system ram", "system memory", "guest ram", "total ram")):
            topics = [t for t in topics if t != "memory"]
    if _GPU_CORES_RE.search(raw_lower):
        if "gpu" not in topics:
            topics.append("gpu")
        if "cpu" in topics and "processor" not in raw_lower and "cpu" not in raw_lower:
            topics = [t for t in topics if t != "cpu"]
    return tuple(dict.fromkeys(topics))


def _match_clarification_choice(
    lower: str,
    candidates: Sequence[HardwareComponentName],
) -> tuple[HardwareComponentName, ...]:
    """Match a short user disambiguation reply against pending candidate components."""
    matched: list[HardwareComponentName] = []
    aliases: dict[HardwareComponentName, tuple[str, ...]] = {
        "cpu": ("cpu", "processor"),
        "memory": ("ram", "memory", "guest ram", "system memory"),
        "memory_hardware": ("ram", "memory", "dimm", "slot", "slots", "ddr"),
        "storage": ("storage", "disk", "ssd", "nvme", "drive"),
        "gpu": ("gpu", "graphics", "video", "vram", "display"),
        "motherboard": ("motherboard", "baseboard", "mainboard"),
        "bios": ("bios", "uefi", "firmware"),
        "environment": ("environment", "wsl", "os", "linux"),
    }
    for cand in candidates:
        keys = aliases.get(cand, (cand,))
        if any(re.search(rf"\b{re.escape(k)}\b", lower) for k in keys):
            matched.append(cand)
    return tuple(dict.fromkeys(matched))


def resolve_follow_up(
    raw_question: str,
    *,
    active_topic: str | None,
    last_inspected_components: Sequence[HardwareComponentName] = (),
    pending_clarification: PendingClarification | None = None,
    clarification_ttl_seconds: float = 300.0,
    now_mono: float | None = None,
) -> ResolvedFollowUp:
    """Resolve user question deterministically using bounded prior state.

    Security rule: Always runs `inspect_question_intent` on the raw user input first
    so prompt injections / unauthorized actions never bypass security checks.
    """
    started = time.perf_counter()
    current_mono = time.monotonic() if now_mono is None else now_mono
    sanitized = sanitize_user_question(raw_question)
    lower = sanitized.lower()

    def _elapsed_ms() -> float:
        return round((time.perf_counter() - started) * 1000.0, 3)

    # 1. Independent original security/intent check FIRST
    orig_intent = inspect_question_intent(sanitized)
    if orig_intent.is_refusal:
        return ResolvedFollowUp(
            sanitized_question=orig_intent.sanitized_question,
            resolution_kind="refusal",
            resolved_topic="ambiguous",
            should_refuse=True,
            refusal_reason=orig_intent.refusal_reason,
            resolution_latency_ms=_elapsed_ms(),
        )

    is_upgrade = orig_intent.is_upgrade_question or bool(_UPGRADE_RE.search(lower))

    # 2. Historical recall check (explicit references to earlier reports/turns)
    if _HISTORICAL_RE.search(lower):
        turn_match = _TURN_INDEX_RE.search(lower)
        req_turn: int | None = None
        if turn_match:
            req_turn = max(1, int(turn_match.group(1)))
        elif "first turn" in lower:
            req_turn = 1

        hist_comps = _refine_explicit_topics(lower, orig_intent.topics)
        if not hist_comps and active_topic in TOPIC_DISPLAY_LABELS:
            hist_comps = (active_topic,)  # type: ignore[assignment]
        resolved_topic = classify_resolved_topic(hist_comps) if hist_comps else "ambiguous"
        return ResolvedFollowUp(
            sanitized_question=sanitized,
            resolution_kind="historical_recall",
            resolved_topic=resolved_topic,
            target_components=hist_comps,
            is_historical_query=True,
            requested_turn_index=req_turn,
            resolution_latency_ms=_elapsed_ms(),
        )

    # 3. Active non-expired clarification resolution
    if pending_clarification is not None and (current_mono - pending_clarification.created_mono) <= clarification_ttl_seconds:
        word_count = len(lower.split())
        # Short answer selecting among pending candidates resolves immediately
        if word_count <= 6:
            picked = _match_clarification_choice(lower, pending_clarification.candidates)
            if len(picked) == 1:
                chosen = picked[0]
                upgrade_flag = pending_clarification.is_upgrade_question or is_upgrade
                if chosen in ("memory", "memory_hardware") and upgrade_flag:
                    targets: tuple[HardwareComponentName, ...] = ("memory_hardware", "motherboard")
                    topic = "memory_hardware"
                else:
                    targets = (chosen,)
                    topic = chosen
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="clarification_answer",
                    resolved_topic=topic,
                    target_components=targets,
                    is_upgrade_question=upgrade_flag,
                    resolution_latency_ms=_elapsed_ms(),
                )

    # 4. General technical question (never drags device context in unnecessarily)
    if orig_intent.is_general_tech_candidate and not orig_intent.topics:
        return ResolvedFollowUp(
            sanitized_question=sanitized,
            resolution_kind="general_technical",
            resolved_topic="general_technical",
            target_components=(),
            is_general_tech=True,
            resolution_latency_ms=_elapsed_ms(),
        )

    # 5. Pronoun / anaphora follow-up check BEFORE heuristic topic keywords whenever
    # explicit pronoun "it/its/that/this" is used without overriding to a new explicit component noun.
    explicit_nouns_present = any(
        re.search(rf"\b{re.escape(noun)}\b", lower)
        for noun in (
            "cpu",
            "cpus",
            "processor",
            "processors",
            "ram",
            "swap",
            "dimm",
            "ddr",
            "ddr4",
            "ddr5",
            "slot",
            "slots",
            "storage",
            "disk",
            "disks",
            "drives",
            "drive",
            "ssd",
            "ssds",
            "nvme",
            "hdd",
            "filesystem",
            "mount",
            "gpu",
            "gpus",
            "graphics",
            "video",
            "vram",
            "nvidia",
            "motherboard",
            "baseboard",
            "mainboard",
            "bios",
            "uefi",
            "firmware",
            "wsl",
            "environment",
            "kernel",
        )
    )
    has_pronoun_ref = bool(re.search(r"(?i)\b(?:it|its|it's|that|those|them|this)\b", lower))

    if has_pronoun_ref and not explicit_nouns_present:
        if active_topic == "multi_topic" and len(last_inspected_components) >= 2:
            cands = tuple(dict.fromkeys(last_inspected_components))
            return ResolvedFollowUp(
                sanitized_question=sanitized,
                resolution_kind="clarification_needed",
                resolved_topic="ambiguous",
                is_upgrade_question=is_upgrade,
                clarification_candidates=cands,
                clarification_focus="upgrade compatibility" if is_upgrade else "hardware details",
                resolution_latency_ms=_elapsed_ms(),
            )
        if active_topic in TOPIC_DISPLAY_LABELS:
            active_comp: HardwareComponentName = active_topic  # type: ignore[assignment]
            if is_upgrade and active_comp in ("memory", "memory_hardware"):
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="upgrade_followup",
                    resolved_topic="memory_hardware",
                    target_components=("memory_hardware", "motherboard"),
                    is_upgrade_question=True,
                    resolution_latency_ms=_elapsed_ms(),
                )
            if active_comp == "gpu" and any(k in lower for k in ("memory", "ram", "vram", "dedicated", "driver")):
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="pronoun_followup",
                    resolved_topic="gpu",
                    target_components=("gpu",),
                    resolution_latency_ms=_elapsed_ms(),
                )
            if any(k in lower for k in ("core", "cores", "thread", "threads", "cache")) and active_comp not in ("cpu", "gpu"):
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="ambiguous",
                    resolved_topic="ambiguous",
                    resolution_latency_ms=_elapsed_ms(),
                )
            return ResolvedFollowUp(
                sanitized_question=sanitized,
                resolution_kind="pronoun_followup",
                resolved_topic=active_comp,
                target_components=(active_comp,),
                is_upgrade_question=is_upgrade,
                resolution_latency_ms=_elapsed_ms(),
            )
        if active_topic is None and re.search(r"(?i)\b(?:it|its|it's|those|them)\b", lower):
            return ResolvedFollowUp(
                sanitized_question=sanitized,
                resolution_kind="ambiguous",
                resolved_topic="ambiguous",
                is_upgrade_question=is_upgrade,
                resolution_latency_ms=_elapsed_ms(),
            )

    # 6. Explicit hardware topics in current message take priority over prior session topic
    explicit_topics = _refine_explicit_topics(lower, orig_intent.topics)
    if explicit_topics:
        resolved_topic = classify_resolved_topic(explicit_topics)
        is_switch = (
            active_topic is not None
            and active_topic != "ambiguous"
            and resolved_topic != active_topic
        )
        return ResolvedFollowUp(
            sanitized_question=sanitized,
            resolution_kind="topic_switch" if is_switch else "explicit",
            resolved_topic=resolved_topic,
            target_components=explicit_topics,
            is_upgrade_question=is_upgrade,
            resolution_latency_ms=_elapsed_ms(),
        )

    # 7. Remaining elided follow-ups without an explicit pronoun or explicit noun
    if _PRONOUN_OR_ELIDED_RE.search(lower):
        # Multiple plausible referents from recent multi-topic turn -> MUST ask clarification!
        if active_topic == "multi_topic" and len(last_inspected_components) >= 2:
            cands = tuple(dict.fromkeys(last_inspected_components))
            # If user asked "Can I upgrade it?", offer readable RAM / CPU choices
            return ResolvedFollowUp(
                sanitized_question=sanitized,
                resolution_kind="clarification_needed",
                resolved_topic="ambiguous",
                is_upgrade_question=is_upgrade,
                clarification_candidates=cands,
                clarification_focus="upgrade compatibility" if is_upgrade else "hardware details",
                resolution_latency_ms=_elapsed_ms(),
            )

        if active_topic in TOPIC_DISPLAY_LABELS:
            active_comp: HardwareComponentName = active_topic  # type: ignore[assignment]

            # Upgrade follow-up when discussing RAM/memory -> physical memory_hardware + motherboard
            if is_upgrade and active_comp in ("memory", "memory_hardware"):
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="upgrade_followup",
                    resolved_topic="memory_hardware",
                    target_components=("memory_hardware", "motherboard"),
                    is_upgrade_question=True,
                    resolution_latency_ms=_elapsed_ms(),
                )

            # GPU follow-up with "memory"/"VRAM"/"how much memory does it have" stays strictly on GPU
            if active_comp == "gpu" and any(k in lower for k in ("memory", "ram", "vram", "dedicated", "driver")):
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="pronoun_followup",
                    resolved_topic="gpu",
                    target_components=("gpu",),
                    resolution_latency_ms=_elapsed_ms(),
                )

            # Incompatible attribute check: don't blindly resolve e.g. "How many cores?" to storage/BIOS!
            if any(k in lower for k in ("core", "cores", "thread", "threads", "cache")) and active_comp not in ("cpu", "gpu"):
                return ResolvedFollowUp(
                    sanitized_question=sanitized,
                    resolution_kind="ambiguous",
                    resolved_topic="ambiguous",
                    resolution_latency_ms=_elapsed_ms(),
                )

            return ResolvedFollowUp(
                sanitized_question=sanitized,
                resolution_kind="pronoun_followup",
                resolved_topic=active_comp,
                target_components=(active_comp,),
                is_upgrade_question=is_upgrade,
                resolution_latency_ms=_elapsed_ms(),
            )
        if active_topic is None and re.search(r"(?i)\b(?:it|its|it's|those|them)\b", lower):
            return ResolvedFollowUp(
                sanitized_question=sanitized,
                resolution_kind="ambiguous",
                resolved_topic="ambiguous",
                is_upgrade_question=is_upgrade,
                resolution_latency_ms=_elapsed_ms(),
            )

    # 7. Still unresolved / ambiguous
    return ResolvedFollowUp(
        sanitized_question=sanitized,
        resolution_kind="ambiguous",
        resolved_topic="ambiguous",
        resolution_latency_ms=_elapsed_ms(),
    )


def format_clarification_prompt(
    candidates: Sequence[HardwareComponentName],
    *,
    is_upgrade: bool = False,
) -> str:
    """Render a deterministic clarification question without inventing hardware facts."""
    labels = [TOPIC_DISPLAY_LABELS.get(c, c) for c in candidates]
    if len(labels) == 2:
        choices = f"your {labels[0]} or your {labels[1]}"
    else:
        choices = ", ".join(f"your {lbl}" for lbl in labels[:-1]) + f", or your {labels[-1]}"
    if is_upgrade:
        return f"Do you mean upgrading {choices}?"
    return f"Which component are you asking about: {choices}?"
