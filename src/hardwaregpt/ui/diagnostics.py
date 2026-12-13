"""Security & Diagnostics page (Page 9) and About HardwareGPT page (Page 10)."""

from __future__ import annotations

from datetime import timezone
from typing import Any

from hardwaregpt.security.privilege import PrivilegePolicy
from hardwaregpt.ui.components import render_kv_cards, render_page_header
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.session_state import (
    KEY_DASHBOARD_CACHE,
    KEY_DISPLAY_TURNS,
    get_session_cache_sizes,
    reset_browser_conversation,
)
from hardwaregpt.ui.theme import format_status_indicator, sanitize_ui_text


def render_security_diagnostics_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    """Render approved tool catalog, least-privilege controls, cache telemetry, and Ollama diagnostics."""
    render_page_header(
        st_module,
        title="Security and Diagnostics",
        subtitle="Approved Phase 1–7 security boundaries, tool registry availability, and browser session resource telemetry.",
    )

    col_btn1, col_btn2 = st_module.columns(2)
    with col_btn1:
        if st_module.button("Check Ollama Service Now", key="diag_ollama_btn", width="stretch"):
            service.get_ollama_status(force=True)
    with col_btn2:
        if st_module.button("Clear Dashboard & Chat Session Memory", key="diag_clear_all_btn", width="stretch"):
            session_state[KEY_DASHBOARD_CACHE] = {}
            reset_browser_conversation(session_state, service=service, new_session=False)
            st_module.success("Cleared cached dashboard snapshots and conversation memory for this browser session.")

    health = service.get_ollama_status(force=False)
    sizes = get_session_cache_sizes(session_state)
    policy = PrivilegePolicy()

    st_module.subheader("Runtime & Security Boundary Summary")
    render_kv_cards(
        st_module,
        [
            ("Network Binding", f"http://{config.bind_address}:{config.port} (loopback only, CORS + XSRF enabled)"),
            ("Command Execution Policy", "Fixed allow-listed binaries, shell=False, bounded output & timeout"),
            ("Privilege Policy", "Unprivileged user only (sudo disabled; restricted hardware returns Unavailable)"),
            ("Ollama Endpoint & Status", f"{format_status_indicator('online' if health.healthy else 'offline')} ({health.endpoint})"),
            ("Model & Context Budget", f"{health.model} | num_ctx={service.llm_config.num_ctx} | num_predict={service.llm_config.num_predict}"),
            ("Deadline & Concurrency", f"Default {service.orchestration_config.overall_deadline_s:.0f}s (max 240s) | max_concurrent={service.orchestration_config.max_concurrent_ai_requests}"),
            ("Dashboard Cache Usage", f"{sizes['dashboard_bytes'] / 1024:.1f} KiB ({len(session_state.get(KEY_DASHBOARD_CACHE, {}))} sections cached)"),
            ("Chat Display & Combined Limit", f"{sizes['chat_bytes'] / 1024:.1f} / {config.max_display_bytes / 1024:.0f} KiB chat | {sizes['total_bytes'] / 1024:.1f} / {config.max_dashboard_state_bytes / 1024:.0f} KiB combined"),
        ],
        columns=2,
    )

    st_module.caption(
        f"Ollama check timestamp: {health.checked_at_utc.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} "
        f"| Ollama version: {sanitize_ui_text(health.version or 'unknown', max_len=64)} "
        f"| Dynamic stale threshold: {config.dynamic_stale_seconds:.0f}s"
    )
    if health.error:
        st_module.warning(f"Latest Ollama check note: {sanitize_ui_text(health.error, max_len=300)}")

    st_module.subheader("Approved Hardware Inspection Tool Registry")
    catalog = service.get_approved_tool_catalog()
    tool_rows = [
        {
            "Tool ID": sanitize_ui_text(item.tool_id, max_len=64),
            "Availability": sanitize_ui_text(item.availability, max_len=32),
            "Permission": sanitize_ui_text(item.required_permission, max_len=48),
            "Timeout (s)": f"{item.timeout_seconds:.1f}",
            "Description": sanitize_ui_text(item.description, max_len=240),
        }
        for item in catalog
    ]
    st_module.dataframe(tool_rows, width="stretch", hide_index=True)

    with st_module.expander("Privacy & Memory Erasure Notes", expanded=False):
        st_module.write(
            "- Serial numbers, hardware UUIDs, MAC addresses, asset tags, hostnames, and Windows host mount paths are filtered before retention or model presentation.\n"
            "- No persistent conversation history, prompts, or telemetry files are written to disk.\n"
            "- Clearing session memory removes UI display turns and ConversationManager state references; it cannot guarantee forensic RAM erasure or immediate eviction of Ollama's internal KV cache.\n"
            f"- Unprivileged execution rule: `unprivileged_read_only` (root={policy.is_running_as_root()})."
        )


def render_about_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    config: UIConfig,
) -> None:
    """Render static Phase 1–8 architecture, WSL scope guide, and project information."""
    render_page_header(
        st_module,
        title="About HardwareGPT",
        subtitle="AI-Powered Linux Hardware Assistant built cleanly across Phases 1–8 without sacrificing determinism or security.",
    )

    st_module.subheader("Architecture Highlights")
    st_module.markdown(
        """
- **Phase 1–2 (Core Inspection):** Fixed allow-listed Linux utilities (`lscpu`, `lsblk`, `df`, `lspci`, `lshw`, `nvidia-smi`, optional `/usr/sbin/dmidecode`) + `ApprovedPathReader` sysfs reads without `sudo` or `shell=True`.
- **Phase 3 (Security Boundary):** Immutable `TOOL_REGISTRY`, schema-enforcing `ToolDispatcher`, stream-bounded subprocess execution, and zero raw telemetry persistence.
- **Phase 4 (Normalization & Evidence):** Deterministic binary/decimal unit conversion, UTC observation timestamps, `EvidenceFact` provenance chains, `CapabilitySummary`, and 64 KiB AI-ready envelopes.
- **Phase 5–6 (Local LLM & Grounded Orchestration):** Local Ollama `http://127.0.0.1:11434` (`qwen2.5:3b`, Q4_K_M, CPU inference, `num_ctx=4096`), native tool selection + deterministic Python answer rendering from verified evidence.
- **Phase 7 (Conversation Memory):** Bounded session-only `ConversationManager` with deterministic follow-up resolution, clarification handling, and strict turn/byte limits.
- **Phase 8 (Local Web UI):** Thin Streamlit presentation layer (`127.0.0.1:8501`), per-browser-session caching (`128 KiB` cap), plain-text XSS/Markdown neutralization, and manual inspection triggers.
"""
    )

    st_module.subheader("WSL2 Scope & Privacy Principles")
    st_module.info(
        "Inside WSL2, Linux sees virtualized guest RAM, virtual root disks, paravirtualized `/dev/dxg` display interfaces, and often blocked SMBIOS/DMI tables. "
        "HardwareGPT never guesses missing physical specs, never reports an unverified GPU list as `0 physical GPUs`, and never accesses host files outside approved Linux paths."
    )

    st_module.caption(
        f"UI Version: Phase 8 | Endpoint: http://{config.bind_address}:{config.port} | "
        f"Model: {service.llm_config.model} (CPU, Q4_K_M)"
    )
