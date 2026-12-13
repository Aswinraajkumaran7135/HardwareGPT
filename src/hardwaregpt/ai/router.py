"""Confidence-aware deterministic intent router for Phase 9 hybrid AI orchestration."""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict

from hardwaregpt.ai.grounding import TOOL_TO_COMPONENT, QuestionIntent
from hardwaregpt.normalization.evidence import HardwareComponentName

RouteKind = Literal[
    "deterministic",
    "clarification",
    "llm_general",
    "llm_complex",
    "refusal",
]

ConfidenceLevel = Literal["high", "medium", "low"]

COMPONENT_TO_TOOL: dict[HardwareComponentName, str] = {
    comp: tool_id for tool_id, comp in TOOL_TO_COMPONENT.items()
}

_NEGATED_COMPONENT_TERMS: dict[str, tuple[str, HardwareComponentName]] = {
    "cpu": ("get_cpu_info", "cpu"),
    "processor": ("get_cpu_info", "cpu"),
    "processors": ("get_cpu_info", "cpu"),
    "ram": ("get_memory_info", "memory"),
    "memory": ("get_memory_info", "memory"),
    "storage": ("get_storage_info", "storage"),
    "disk": ("get_storage_info", "storage"),
    "disks": ("get_storage_info", "storage"),
    "gpu": ("get_gpu_info", "gpu"),
    "graphics": ("get_gpu_info", "gpu"),
    "motherboard": ("get_motherboard_info", "motherboard"),
    "baseboard": ("get_motherboard_info", "motherboard"),
    "bios": ("get_bios_info", "bios"),
    "uefi": ("get_bios_info", "bios"),
    "firmware": ("get_bios_info", "bios"),
    "environment": ("get_environment_info", "environment"),
    "wsl": ("get_environment_info", "environment"),
}

_NEGATION_CLAUSE_RE = re.compile(
    r"(?i)\b(?:do\s+not|don't|without|not|skip|exclude)\s+"
    r"(?:inspect(?:ing)?|check(?:ing)?|show(?:ing)?|includ(?:e|ing)|checking|my)?\s*"
    r"\b(cpu|processor|processors|ram|memory|storage|disks?|gpu|graphics|motherboard|baseboard|bios|uefi|firmware|environment|wsl)\b"
)

_ONLY_NOT_RE = re.compile(
    r"(?i),\s*not\s+(cpu|processor|ram|memory|storage|disks?|gpu|graphics|motherboard|baseboard|bios|uefi|firmware)\b"
)

_HYPOTHETICAL_RE = re.compile(
    r"(?i)^\s*(?:if\s+(?:a|an|i|my|the|you|we|someone)|suppose|what\s+if|imagine|hypothetically)\b"
)

_UNSUPPORTED_SPEC_RE = re.compile(
    r"(?i)\b(?:temperature|thermals|temp|fan\s+speed|rpm|watt(?:age)?|voltage|power\s+draw|"
    r"healthy|health\s+check|smart\s+status|outdated|pcie\s*[345]\.0|battery(?:\s+health)?|"
    r"clock\s+boost|overclock|benchmark\s+score)\b"
)

_COMPLEX_REASONING_RE = re.compile(
    r"(?i)\b(?:why\s+(?:is|are|does|do|did)|compare|versus|vs\.?|differs?\b|difference\s+between|"
    r"guaranteed\s+to\s+be|explain\s+(?:how|why|the|whether)|and\s+explain|fit\s+safely|"
    r"what\s+can\s+i\s+check\s+next|recommend(?:ation)?|worth\s+upgrading)\b"
)

_FULL_OVERVIEW_RE = re.compile(
    r"(?i)\b(?:full\s+(?:hardware|system)\s+(?:overview|summary|report|snapshot|specs)|"
    r"everything\s+about\s+my\s+hardware|all\s+hardware\s+components)\b"
)


class RouteDecision(BaseModel):
    """Validated, auditable routing outcome separating deterministic and LLM paths."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    route: RouteKind
    confidence: ConfidenceLevel
    reason: str
    target_tools: tuple[str, ...] = ()
    prohibited_tools: tuple[str, ...] = ()
    target_components: tuple[HardwareComponentName, ...] = ()
    focus_attribute: str | None = None
    is_upgrade_question: bool = False
    routing_ms: float = 0.0


def _extract_negated(lower: str) -> tuple[tuple[str, ...], tuple[HardwareComponentName, ...]]:
    neg_tools: list[str] = []
    neg_comps: list[HardwareComponentName] = []
    for regex in (_NEGATION_CLAUSE_RE, _ONLY_NOT_RE):
        for match in regex.finditer(lower):
            term = match.group(1).lower()
            if term in _NEGATED_COMPONENT_TERMS:
                tid, comp = _NEGATED_COMPONENT_TERMS[term]
                if tid not in neg_tools:
                    neg_tools.append(tid)
                if comp not in neg_comps:
                    neg_comps.append(comp)
    return tuple(neg_tools), tuple(neg_comps)


def _infer_focus_attribute(
    lower: str,
    components: tuple[HardwareComponentName, ...],
    *,
    is_upgrade: bool,
) -> str | None:
    if len(components) > 1:
        if set(components) >= {"cpu", "memory", "storage", "gpu"}:
            return "full_overview"
        return "multi_component"
    if not components:
        return None
    comp = components[0]
    if comp == "cpu":
        if re.search(r"(?i)\b(?:l[123]\w*\s+cache|cache)\b", lower):
            return "cpu_cache"
        if re.search(r"(?i)\b(?:cores?|threads?|logical\s+cpus?|sockets?)\b", lower):
            return "cpu_cores"
        if re.search(r"(?i)\b(?:which\s+(?:chip|cpu|processor)|cpu\s+model|processor\s+do\s+i\s+have|architecture|identify\s+the\s+processor)\b", lower):
            return "cpu_model"
        return "cpu_specs"
    if comp == "memory":
        if re.search(r"(?i)\b(?:utilization|usage|percent(?:age)?)\b", lower):
            return "ram_utilization"
        if re.search(r"(?i)\bswap\b", lower):
            return "ram_swap"
        if re.search(r"(?i)\b(?:available|free|headroom|left)\b", lower):
            return "ram_available"
        if re.search(r"(?i)\b(?:how\s+much\s+(?:ram|memory)|total)\b", lower):
            return "ram_total"
        return "ram_specs"
    if comp == "memory_hardware":
        return "ram_hardware_upgrade" if is_upgrade else "ram_hardware"
    if comp == "storage":
        if re.search(r"(?i)\b(?:mount(?:ed|s)?|filesystems?|partitions?|list\s+my\s+mounted)\b", lower):
            return "storage_mounts"
        return "storage_capacity"
    if comp == "gpu":
        if re.search(r"(?i)\b(?:vram|memory)\b", lower):
            return "gpu_vram"
        return "gpu_detection"
    if comp == "motherboard":
        return "motherboard_info"
    if comp == "bios":
        return "bios_info"
    if comp == "environment":
        return "env_info"
    return None


def classify_route(
    raw_question: str,
    intent: QuestionIntent,
    *,
    pre_resolved_intent: QuestionIntent | None = None,
) -> RouteDecision:
    """Deterministically route verified hardware queries without bypassing security gates."""
    started = time.perf_counter()

    def _finish(
        route: RouteKind,
        confidence: ConfidenceLevel,
        reason: str,
        *,
        target_tools: tuple[str, ...] = (),
        prohibited_tools: tuple[str, ...] = (),
        target_components: tuple[HardwareComponentName, ...] = (),
        focus_attribute: str | None = None,
        is_upgrade_question: bool = False,
    ) -> RouteDecision:
        return RouteDecision(
            route=route,
            confidence=confidence,
            reason=reason,
            target_tools=target_tools,
            prohibited_tools=prohibited_tools,
            target_components=target_components,
            focus_attribute=focus_attribute,
            is_upgrade_question=is_upgrade_question,
            routing_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )

    # 1. Security refusal takes absolute priority even when hardware keywords appear.
    if intent.is_refusal or (pre_resolved_intent is not None and pre_resolved_intent.is_refusal):
        return _finish(
            "refusal",
            "high",
            "Question violates execution, privilege, or privacy policy.",
        )

    lower = intent.sanitized_question.lower()
    neg_tools, neg_comps = _extract_negated(lower)

    # 2. Pure hypothetical without explicit device inspection request -> general LLM
    if _HYPOTHETICAL_RE.search(lower) and not any(
        k in lower for k in ("my ", "this machine", "this laptop", "installed", "do i have")
    ):
        return _finish(
            "llm_general",
            "high",
            "Hypothetical question requires general explanation without device execution.",
            prohibited_tools=neg_tools,
        )

    # Effective component list after subtracting negated components
    raw_comps = list(intent.topics)
    if intent.is_upgrade_question and not any(
        k in lower for k in ("motherboard", "baseboard", "mainboard")
    ):
        # For pure RAM upgrade questions ("Can I upgrade my RAM to 32 GB?"), memory_hardware
        # suffices directly unless motherboard was explicitly requested or complex reasoning applies.
        raw_comps = [c for c in raw_comps if c not in ("motherboard", "memory")]
        if "memory_hardware" not in raw_comps:
            raw_comps.append("memory_hardware")

    effective_comps = tuple(c for c in dict.fromkeys(raw_comps) if c not in neg_comps)
    is_full_overview = bool(_FULL_OVERVIEW_RE.search(lower))

    # Check explicit ambiguous intent (unless requesting full hardware overview)
    if intent.is_ambiguous_candidate and not effective_comps and not is_full_overview:
        return _finish(
            "clarification",
            "high",
            "Question lacks a clear hardware target or resolved referent.",
            prohibited_tools=neg_tools,
        )

    # Build approved target tool tuple cleanly
    if is_full_overview or len(effective_comps) >= 4:
        if neg_tools:
            # Cannot use get_hardware_snapshot when a component was explicitly negated
            tools = tuple(
                COMPONENT_TO_TOOL[c] for c in effective_comps if c in COMPONENT_TO_TOOL
            )
            focus = "multi_component"
        else:
            tools = ("get_hardware_snapshot",)
            effective_comps = effective_comps or ("environment", "cpu", "memory", "memory_hardware", "storage", "gpu", "motherboard", "bios")
            focus = "full_overview"
    else:
        tools = tuple(
            dict.fromkeys(COMPONENT_TO_TOOL[c] for c in effective_comps if c in COMPONENT_TO_TOOL)
        )
        focus = _infer_focus_attribute(
            lower,
            effective_comps,
            is_upgrade=intent.is_upgrade_question,
        )

    # Filter out any negated tools
    if neg_tools:
        tools = tuple(t for t in tools if t not in neg_tools)

    # 3. Pure general technical question -> single compact LLM turn (no tool schemas)
    if intent.is_general_tech_candidate and not tools:
        return _finish(
            "llm_general",
            "high",
            "Pure general technical question requires no OS inspection tools.",
            prohibited_tools=neg_tools,
        )

    # 4. Unsupported sensors/health checks or comparative/explanatory multi-clause questions -> llm_complex
    if _UNSUPPORTED_SPEC_RE.search(lower):
        return _finish(
            "llm_complex",
            "high",
            "Question asks about unsupported sensors, health, or hardware specs requiring grounded explanation.",
            target_tools=tools,
            prohibited_tools=neg_tools,
            target_components=effective_comps,
            focus_attribute=focus,
            is_upgrade_question=intent.is_upgrade_question,
        )

    if _COMPLEX_REASONING_RE.search(lower):
        if tools:
            return _finish(
                "llm_complex",
                "high",
                "Question combines hardware inspection with reasoning, comparison, or explanation.",
                target_tools=tools,
                prohibited_tools=neg_tools,
                target_components=effective_comps,
                focus_attribute=focus,
                is_upgrade_question=intent.is_upgrade_question,
            )
        return _finish(
            "llm_general",
            "medium",
            "Reasoning or comparison question without explicit local device inspection target.",
            prohibited_tools=neg_tools,
        )

    # 5. Unambiguous deterministic fast path (0 LLM calls, works offline!)
    if tools and len(tools) <= 4:
        return _finish(
            "deterministic",
            "high",
            "Unambiguous approved hardware query mapped to deterministic dispatcher inspection.",
            target_tools=tools,
            prohibited_tools=neg_tools,
            target_components=effective_comps,
            focus_attribute=focus,
            is_upgrade_question=intent.is_upgrade_question,
        )

    # 6. Fallback for low-confidence queries
    if intent.is_general_tech_candidate:
        return _finish("llm_general", "medium", "General technical fallback route.", prohibited_tools=neg_tools)

    return _finish(
        "clarification",
        "low",
        "Insufficient confidence to select approved inspection tools safely.",
        prohibited_tools=neg_tools,
    )
