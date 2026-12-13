"""Shared Streamlit presentation components for HardwareGPT."""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from hardwaregpt.normalization.capabilities import CapabilitySummary
from hardwaregpt.normalization.evidence import EvidenceAvailabilityStatus, EvidenceFact, HardwareScope
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.evidence import build_capability_rows, build_evidence_table_rows, filter_facts_for_components
from hardwaregpt.ui.services import DashboardObservationBundle, HardwareGPTService
from hardwaregpt.ui.session_state import (
    compute_bundle_age_seconds,
    get_dashboard_snapshot_for_section,
    store_dashboard_snapshot,
)
from hardwaregpt.ui.theme import (
    format_status_indicator,
    get_package_version,
    render_safe_plain_block,
    sanitize_ui_text,
)


def render_page_header(
    st_module: Any,
    *,
    title: str,
    subtitle: str,
) -> None:
    """Render clean dark/light compatible page heading using static trusted copy."""
    st_module.title(title)
    st_module.caption(subtitle)


def render_status_banner(
    st_module: Any,
    status: str,
    *,
    detail: str | None = None,
) -> None:
    """Render an accessible text + prefix status callout (never color-only)."""
    indicator = format_status_indicator(status)
    text = f"{indicator} — {sanitize_ui_text(detail, max_len=512)}" if detail else indicator
    normalized = status.strip().lower()
    if normalized in ("offline", "failed", "error", "unavailable"):
        st_module.error(text)
    elif normalized in ("stale", "partial", "clarification", "clarification_required", "warning"):
        st_module.warning(text)
    elif normalized in ("not_inspected", "historical"):
        st_module.info(text)
    else:
        st_module.success(text)


def render_freshness_bar(
    st_module: Any,
    *,
    section_key: str,
    bundle: DashboardObservationBundle | None,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
    button_label: str = "Refresh Hardware Data",
) -> DashboardObservationBundle | None:
    """Render explicit manual refresh button + freshness age badge without auto-polling."""
    col_status, col_action = st_module.columns([3, 1])

    with col_action:
        clicked = st_module.button(
            button_label,
            key=f"refresh_btn_{section_key}",
            type="primary",
            width="stretch",
        )

    if clicked:
        with st_module.spinner(f"Running approved inspection for '{section_key}'..."):
            try:
                new_bundle = service.inspect_dashboard_section(section_key)
                store_dashboard_snapshot(session_state, new_bundle, config=config)
                bundle = new_bundle
            except Exception as exc:
                safe_err = sanitize_ui_text(str(exc), max_len=300)
                if bundle is not None:
                    retained = bundle.model_copy(
                        update={
                            "refresh_error": safe_err,
                            "is_stale_retained": True,
                        }
                    )
                    store_dashboard_snapshot(session_state, retained, config=config)
                    bundle = retained
                else:
                    st_module.error(f"{format_status_indicator('failed')}: {safe_err}")

    with col_status:
        if bundle is None:
            st_module.info(
                f"{format_status_indicator('not_inspected')} — Click '{button_label}' "
                "to run read-only inspection via ToolDispatcher. Page navigation never runs inspections automatically."
            )
        else:
            age_s = compute_bundle_age_seconds(bundle)
            ts_str = bundle.observed_at_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            source_note = (
                f"from full overview snapshot"
                if bundle.section != section_key and bundle.section == "overview"
                else f"section={bundle.section}"
            )
            if bundle.is_stale_retained or bundle.refresh_error:
                st_module.warning(
                    f"{format_status_indicator('historical')} — Retained cached telemetry from {ts_str} "
                    f"(age {age_s:.0f}s, {source_note}). Latest refresh failed: "
                    f"{sanitize_ui_text(bundle.refresh_error or 'unknown error', max_len=240)}"
                )
            elif age_s >= config.dynamic_stale_seconds:
                st_module.warning(
                    f"{format_status_indicator('stale')} — Cached telemetry inspected at {ts_str} "
                    f"(age {age_s:.0f}s >= {config.dynamic_stale_seconds:.0f}s threshold, {source_note}). "
                    "Click refresh for fresh observations."
                )
            else:
                st_module.success(
                    f"{format_status_indicator('available')} — Inspected at {ts_str} "
                    f"(age {age_s:.0f}s, {source_note}, cached per browser session)."
                )

    return get_dashboard_snapshot_for_section(session_state, section_key) if bundle is not None else None


def render_kv_cards(
    st_module: Any,
    items: Sequence[tuple[str, str]],
    *,
    columns: int = 2,
) -> None:
    """Render sanitized label/value metrics safely in responsive columns."""
    cols = st_module.columns(columns)
    for idx, (label, value) in enumerate(items):
        with cols[idx % columns]:
            with st_module.container(border=True):
                st_module.caption(sanitize_ui_text(label, max_len=96))
                render_safe_plain_block(st_module, value, max_len=512)


def render_scope_and_limitations(
    st_module: Any,
    *,
    availability_status: EvidenceAvailabilityStatus,
    scope: HardwareScope,
    limitations: Sequence[str],
    unavailable_reason: str | None = None,
) -> None:
    """Display scope badge, availability pill, and sanitized hardware limitations."""
    with st_module.container(border=True):
        c1, c2 = st_module.columns(2)
        with c1:
            st_module.caption("Availability Status")
            st_module.write(format_status_indicator(availability_status))
        with c2:
            st_module.caption("Hardware Scope")
            st_module.write(f"`{sanitize_ui_text(scope, max_len=64)}`")

        if unavailable_reason:
            st_module.warning(f"Unavailable reason: {sanitize_ui_text(unavailable_reason, max_len=512)}")

        if limitations:
            st_module.caption("Observed Limitations & Scope Notes")
            for lim in limitations:
                render_safe_plain_block(st_module, f"• {lim}", max_len=512)


def render_evidence_and_capabilities_panel(
    st_module: Any,
    *,
    evidence: tuple[EvidenceFact, ...],
    capabilities: CapabilitySummary,
    components: tuple[str, ...] | None = None,
    capability_names: tuple[str, ...] | None = None,
) -> None:
    """Render capability assessment rows and provenance ledger facts cleanly."""
    filtered_facts = filter_facts_for_components(evidence, components)
    cap_rows = build_capability_rows(capabilities, capability_names=capability_names)

    if cap_rows:
        with st_module.expander("Capability Assessment & Verification Scope", expanded=False):
            st_module.dataframe(cap_rows, width="stretch", hide_index=True)

    with st_module.expander(f"Evidence & Provenance Ledger ({len(filtered_facts)} facts)", expanded=False):
        if not filtered_facts:
            st_module.info("No evidence facts recorded for this section yet.")
        else:
            rows = build_evidence_table_rows(filtered_facts)
            st_module.dataframe(rows, width="stretch", hide_index=True)


def render_app_footer(
    st_module: Any,
    *,
    service: HardwareGPTService,
    config: UIConfig,
) -> None:
    """Render honest status footer derived strictly from actual runtime configuration & metadata."""
    from hardwaregpt.ui.services import OllamaHealthSnapshot

    version = get_package_version()
    health = service.peek_ollama_status() if hasattr(service, "peek_ollama_status") else None
    if not isinstance(health, OllamaHealthSnapshot):
        health = service.get_ollama_status(force=False)
    if not getattr(health, "verified", True):
        ai_label = "Local AI: Unverified"
    elif health.healthy and getattr(health, "model_available", True) is False:
        ai_label = f"Local AI: Ollama online, {health.model} unavailable"
    elif health.healthy:
        ai_label = f"Local AI: Online ({health.model})"
    else:
        ai_label = "Local AI: Offline (deterministic hardware inspection available)"

    no_cloud_env = os.environ.get("OLLAMA_NO_CLOUD") == "1"
    cloud_label = (
        "No-cloud verified (OLLAMA_NO_CLOUD=1, local loopback client)"
        if no_cloud_env
        else "Local loopback endpoint only (127.0.0.1; no cloud fallback in client)"
    )

    st_module.divider()
    st_module.caption(
        f"HardwareGPT v{version} • {ai_label} • Read-only hardware inspection (no sudo) • "
        f"{cloud_label} • Bind: {config.bind_address}:{config.port}"
    )
