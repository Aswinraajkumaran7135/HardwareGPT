"""Sidebar navigation, live Ollama status display, and scope guardrails."""

from __future__ import annotations

from datetime import timezone
from typing import Any

from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.session_state import (
    KEY_CURRENT_PAGE,
    KEY_DISPLAY_TURNS,
    KEY_SESSION_HANDLE,
    get_session_cache_sizes,
)
from hardwaregpt.ui.theme import format_status_indicator, sanitize_ui_text

PAGE_AI_ASSISTANT = "AI Assistant"
PAGE_SYSTEM_OVERVIEW = "System Overview"
PAGE_PROCESSOR = "Processor"
PAGE_MEMORY = "Memory"
PAGE_STORAGE = "Storage"
PAGE_GRAPHICS = "Graphics"
PAGE_MOTHERBOARD = "Motherboard"
PAGE_BIOS = "BIOS and Firmware"
PAGE_SECURITY = "Security and Diagnostics"
PAGE_ABOUT = "About HardwareGPT"

PAGE_DEFINITIONS: tuple[str, ...] = (
    PAGE_AI_ASSISTANT,
    PAGE_SYSTEM_OVERVIEW,
    PAGE_PROCESSOR,
    PAGE_MEMORY,
    PAGE_STORAGE,
    PAGE_GRAPHICS,
    PAGE_MOTHERBOARD,
    PAGE_BIOS,
    PAGE_SECURITY,
    PAGE_ABOUT,
)


def render_sidebar(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> str:
    """Render static navigation and session-scoped telemetry without auto-running tools."""
    with st_module.sidebar:
        st_module.markdown("## HardwareGPT")
        st_module.caption("Local AI-Powered Linux Hardware Assistant")
        st_module.divider()

        current = session_state.get(KEY_CURRENT_PAGE, PAGE_AI_ASSISTANT)
        if current not in PAGE_DEFINITIONS:
            current = PAGE_AI_ASSISTANT
            session_state[KEY_CURRENT_PAGE] = current

        selected_page = st_module.radio(
            "Navigation",
            options=PAGE_DEFINITIONS,
            key=KEY_CURRENT_PAGE,
        )

        st_module.divider()
        st_module.caption("Local LLM Service")

        refresh_health = st_module.button(
            "Check Ollama Status",
            key="sidebar_check_ollama_btn",
            width="stretch",
        )
        health = service.get_ollama_status(force=bool(refresh_health))
        checked_str = health.checked_at_utc.astimezone(timezone.utc).strftime("%H:%M:%S UTC")

        if health.healthy:
            st_module.success(f"{format_status_indicator('online')} (`{health.endpoint}`)")
        else:
            st_module.error(f"{format_status_indicator('offline')} (`{health.endpoint}`)")
            if health.error:
                st_module.caption(sanitize_ui_text(health.error, max_len=200))

        st_module.caption(
            f"Model: `{sanitize_ui_text(health.model, max_len=64)}` | "
            f"ctx `{service.llm_config.num_ctx}` | checked `{checked_str}`"
        )

        st_module.divider()
        turns = session_state.get(KEY_DISPLAY_TURNS, [])
        session_handle = session_state.get(KEY_SESSION_HANDLE)
        ctx_view = service.get_session_context_view(session_handle)
        sizes = get_session_cache_sizes(session_state)

        st_module.caption("Browser Session State")
        st_module.text(
            f"Turns shown: {len(turns)} / {config.max_display_turns}\n"
            f"Active topic: {ctx_view.active_topic if ctx_view and ctx_view.active_topic else 'none'}\n"
            f"UI memory: {sizes['total_bytes'] / 1024:.1f} / {config.max_dashboard_state_bytes / 1024:.0f} KiB"
        )
        st_module.caption(
            "Bind: loopback 127.0.0.1 only • Unprivileged • In-memory only (cleared on reset/close)"
        )

    return str(selected_page)
