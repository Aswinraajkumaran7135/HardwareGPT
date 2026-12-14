"""Sidebar navigation with icons, HardwareGPT branding, conversation controls, and Ollama status."""

from __future__ import annotations

import time
from datetime import timezone
from typing import Any

from hardwaregpt.ui.assets import HARDWAREGPT_LOGO_SVG
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.session_state import (
    KEY_CURRENT_PAGE,
    KEY_DISPLAY_TURNS,
    KEY_IN_FLIGHT,
    KEY_LAST_STATUS_NOTE,
    KEY_SESSION_HANDLE,
    get_session_cache_sizes,
    reset_browser_conversation,
)
from hardwaregpt.ui.theme import format_status_indicator, get_package_version, sanitize_ui_text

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

PAGE_ICONS: dict[str, str] = {
    PAGE_AI_ASSISTANT: "💬",
    PAGE_SYSTEM_OVERVIEW: "🖥️",
    PAGE_PROCESSOR: "⚙️",
    PAGE_MEMORY: "🧠",
    PAGE_STORAGE: "💾",
    PAGE_GRAPHICS: "🎮",
    PAGE_MOTHERBOARD: "🔌",
    PAGE_BIOS: "🛡️",
    PAGE_SECURITY: "🔒",
    PAGE_ABOUT: "ℹ️",
}


def render_sidebar(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> str:
    """Render compact ChatGPT-style sidebar: branding + Ollama status + New Chat/Reset + navigation."""
    with st_module.sidebar:
        st_module.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;padding-bottom:0.2rem;'>"
            f"<div class='hwgpt-sb-logo' style='width:36px;height:36px;flex-shrink:0;'>{HARDWAREGPT_LOGO_SVG}</div>"
            f"<div><div style='font-weight:700;font-size:1.08rem;line-height:1.15;'>HardwareGPT</div>"
            f"<div style='font-size:0.75rem;opacity:0.74;'>Linux Hardware Assistant</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        is_busy = bool(session_state.get(KEY_IN_FLIGHT, False))

        def _on_new_chat() -> None:
            reset_browser_conversation(session_state, service=service, new_session=True)
            session_state[KEY_CURRENT_PAGE] = PAGE_AI_ASSISTANT
            session_state[KEY_LAST_STATUS_NOTE] = None

        def _on_reset_memory() -> None:
            reset_browser_conversation(session_state, service=service, new_session=False)
            session_state[KEY_LAST_STATUS_NOTE] = "Conversation memory cleared (in-memory only)."

        # Essential conversation controls immediately below branding (no scrolling needed)
        c_new, c_reset = st_module.columns(2)
        with c_new:
            st_module.button(
                "New Chat",
                key="sidebar_new_chat_btn",
                type="primary",
                disabled=is_busy,
                width="stretch",
                on_click=_on_new_chat,
                help="Start a fresh conversation and restore the welcome screen.",
            )
        with c_reset:
            st_module.button(
                "Reset Memory",
                key="sidebar_reset_btn",
                disabled=is_busy,
                width="stretch",
                on_click=_on_reset_memory,
                help="Clear in-memory turns, topic state, and historical observations for this session.",
            )

        # Compact Ollama status strip directly near branding
        c_status, c_refresh = st_module.columns([0.74, 0.26])
        with c_refresh:
            refresh_health = st_module.button(
                "↻",
                key="sidebar_check_ollama_btn",
                disabled=is_busy,
                width="stretch",
                help="Refresh local Ollama connectivity and model status.",
            )
        health = service.get_ollama_status(force=bool(refresh_health))
        checked_str = health.checked_at_utc.astimezone(timezone.utc).strftime("%H:%M:%S UTC")
        age_s = max(0.0, time.monotonic() - health.checked_mono)
        model_label = sanitize_ui_text(health.model, max_len=48)

        with c_status:
            if not getattr(health, "verified", True):
                st_module.caption(f"{format_status_indicator('unverified')} `{model_label}`")
            elif health.healthy and getattr(health, "model_available", True) is False:
                st_module.warning(f"{format_status_indicator('model_unavailable')} `{model_label}`")
            elif health.healthy:
                st_module.caption(f"{format_status_indicator('online')} `{model_label}`\nChecked `{checked_str}` ({age_s:.0f}s ago)")
            else:
                st_module.error(f"{format_status_indicator('offline')} `{health.endpoint}`")

        if not health.healthy and health.error:
            st_module.caption(f"Offline note: {sanitize_ui_text(health.error, max_len=140)}")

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
        turns = session_state.get(KEY_DISPLAY_TURNS, [])
        session_handle = session_state.get(KEY_SESSION_HANDLE)
        ctx_view = service.get_session_context_view(session_handle)
        sizes = get_session_cache_sizes(session_state)
        pkg_ver = get_package_version()

        with st_module.expander("Session & Runtime", expanded=False):
            st_module.text(
                f"Turns shown: {len(turns)} / {config.max_display_turns}\n"
                f"Active topic: {ctx_view.active_topic if ctx_view and ctx_view.active_topic else 'none'}\n"
                f"UI memory: {sizes['total_bytes'] / 1024:.1f} / {config.max_dashboard_state_bytes / 1024:.0f} KiB"
            )

        st_module.caption(
            f"HardwareGPT v{pkg_ver} • Read-only (no sudo) • Loopback {config.bind_address}:{config.port}"
        )

    return str(selected_page)
