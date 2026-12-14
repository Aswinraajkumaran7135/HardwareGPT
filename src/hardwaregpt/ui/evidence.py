"""Pure formatting and provenance-inspection helpers for the HardwareGPT UI."""

from __future__ import annotations

from typing import Iterable

from hardwaregpt.normalization.capabilities import CapabilityItem, CapabilitySummary
from hardwaregpt.normalization.evidence import EvidenceAvailabilityStatus, EvidenceFact
from hardwaregpt.normalization.normalizer import (
    NormalizedByteSize,
    NormalizedGpu,
)
from hardwaregpt.ui.theme import sanitize_ui_text


def format_optional_text(value: str | None, *, fallback: str = "Unavailable / Not reported") -> str:
    """Sanitize an optional hardware string or return an explicit unavailable label."""
    if value is None:
        return fallback
    cleaned = sanitize_ui_text(value, max_len=256)
    return cleaned if cleaned else fallback


def format_optional_int(value: int | None, *, suffix: str = "", fallback: str = "Unavailable") -> str:
    """Format an optional integer without ever turning None into 0."""
    if value is None:
        return fallback
    return f"{value}{suffix}"


def format_byte_size_pair(size: NormalizedByteSize | None, *, fallback: str = "Unavailable") -> str:
    """Render both binary GiB/MiB and decimal GB plus exact byte count cleanly."""
    if size is None:
        return fallback
    if size.binary_gib is not None and size.binary_gib >= 1.0:
        primary = f"{size.binary_gib:.2f} GiB"
    elif size.binary_mib is not None:
        primary = f"{size.binary_mib:.1f} MiB"
    else:
        primary = f"{size.raw_bytes} B"

    if size.decimal_gb is not None and size.decimal_gb >= 0.1:
        decimal = f"{size.decimal_gb:.2f} GB"
    elif size.decimal_mb is not None:
        decimal = f"{size.decimal_mb:.1f} MB"
    else:
        decimal = f"{size.raw_bytes} B"

    return f"{primary} ({decimal}, {size.raw_bytes:,} bytes)"


def summarize_gpu_presence(gpu: NormalizedGpu) -> tuple[str, str]:
    """Never state '0 physical GPUs' when physical GPUs are unverified in Linux/WSL."""
    if gpu.physical_gpus:
        count = len(gpu.physical_gpus)
        return (
            f"{count} physical GPU(s) verified",
            f"Verified physical GPU adapter count: {count}",
        )
    note = sanitize_ui_text(
        gpu.physical_gpu_presence_note
        or "Physical GPU count is unknown or unavailable from this inspection environment.",
        max_len=512,
    )
    return ("No physical GPU independently verified", note)


def filter_facts_for_components(
    evidence: Iterable[EvidenceFact],
    components: tuple[str, ...] | None = None,
) -> tuple[EvidenceFact, ...]:
    """Filter evidence facts to one or more component names in deterministic order."""
    if not components:
        return tuple(evidence)
    allowed = set(components)
    return tuple(fact for fact in evidence if fact.component in allowed)


def build_evidence_table_rows(facts: Iterable[EvidenceFact]) -> list[dict[str, str]]:
    """Convert EvidenceFact records into sanitized plain-text rows for table rendering."""
    rows: list[dict[str, str]] = []
    for fact in facts:
        val_str = "null" if fact.value is None else sanitize_ui_text(str(fact.value), max_len=240)
        derived = ", ".join(fact.derived_from) if fact.derived_from else "direct observation"
        rows.append(
            {
                "Fact ID": sanitize_ui_text(fact.fact_id, max_len=128),
                "Component": sanitize_ui_text(fact.component, max_len=64),
                "Attribute": sanitize_ui_text(fact.attribute, max_len=128),
                "Value": val_str,
                "Unit": sanitize_ui_text(fact.unit or "-", max_len=32),
                "Kind": sanitize_ui_text(fact.fact_kind, max_len=32),
                "Status": sanitize_ui_text(fact.availability_status, max_len=32),
                "Scope": sanitize_ui_text(fact.scope, max_len=64),
                "Source": sanitize_ui_text(fact.source, max_len=64),
                "Derived From": sanitize_ui_text(derived, max_len=200),
            }
        )
    return rows


def build_capability_rows(
    summary: CapabilitySummary,
    *,
    capability_names: tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    """Format CapabilityItem entries into sanitized plain-text display rows."""
    allowed = set(capability_names) if capability_names else None
    rows: list[dict[str, str]] = []
    items: tuple[CapabilityItem, ...] = summary.capabilities
    for item in items:
        if allowed is not None and item.capability_id not in allowed:
            continue
        rows.append(
            {
                "Capability": sanitize_ui_text(item.label, max_len=80),
                "ID": sanitize_ui_text(item.capability_id, max_len=64),
                "Status": sanitize_ui_text(item.availability_status, max_len=32),
                "Scope": sanitize_ui_text(item.scope, max_len=64),
                "Supporting Facts": str(len(item.supporting_fact_ids)),
                "Reason / Limitation": sanitize_ui_text(
                    item.unavailable_reason or "; ".join(item.limitations) or "Verified",
                    max_len=280,
                ),
            }
        )
    return rows


def is_component_unavailable(status: EvidenceAvailabilityStatus) -> bool:
    """Return True when hardware data is unavailable or failed."""
    return status in ("unavailable", "not_inspected", "unknown")
