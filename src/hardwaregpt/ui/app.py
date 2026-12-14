"""Streamlit application entrypoint for HardwareGPT (Phase 8)."""

from __future__ import annotations

from typing import Any

from hardwaregpt.ui.assets import HARDWAREGPT_FAVICON_DATA_URI
from hardwaregpt.ui.chat import render_ai_assistant_page
from hardwaregpt.ui.components import render_app_footer
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.dashboard import (
    render_bios_page,
    render_graphics_page,
    render_memory_page,
    render_motherboard_page,
    render_processor_page,
    render_storage_page,
    render_system_overview_page,
)
from hardwaregpt.ui.diagnostics import render_about_page, render_security_diagnostics_page
from hardwaregpt.ui.navigation import (
    PAGE_ABOUT,
    PAGE_AI_ASSISTANT,
    PAGE_BIOS,
    PAGE_GRAPHICS,
    PAGE_MEMORY,
    PAGE_MOTHERBOARD,
    PAGE_PROCESSOR,
    PAGE_SECURITY,
    PAGE_STORAGE,
    PAGE_SYSTEM_OVERVIEW,
    render_sidebar,
)
from hardwaregpt.ui.services import HardwareGPTService
from hardwaregpt.ui.session_state import init_browser_state
from hardwaregpt.ui.theme import STATIC_UI_CSS


def run_app_with_service(
    service: HardwareGPTService,
    *,
    st_module: Any | None = None,
    config: UIConfig | None = None,
    inject_css: bool = True,
) -> None:
    """Render the active HardwareGPT UI page using the supplied HardwareGPTService."""
    if st_module is None:
        import streamlit as st_module  # type: ignore[no-redef]

    ui_cfg = config or service.ui_config
    init_browser_state(st_module.session_state)

    if inject_css:
        st_module.markdown(STATIC_UI_CSS, unsafe_allow_html=True)

    selected_page = render_sidebar(
        st_module,
        service=service,
        session_state=st_module.session_state,
        config=ui_cfg,
    )

    if selected_page == PAGE_AI_ASSISTANT:
        render_ai_assistant_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_SYSTEM_OVERVIEW:
        render_system_overview_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_PROCESSOR:
        render_processor_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_MEMORY:
        render_memory_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_STORAGE:
        render_storage_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_GRAPHICS:
        render_graphics_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_MOTHERBOARD:
        render_motherboard_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_BIOS:
        render_bios_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_SECURITY:
        render_security_diagnostics_page(
            st_module,
            service=service,
            session_state=st_module.session_state,
            config=ui_cfg,
        )
    elif selected_page == PAGE_ABOUT:
        render_about_page(
            st_module,
            service=service,
            config=ui_cfg,
        )

    if selected_page != PAGE_AI_ASSISTANT:
        render_app_footer(st_module, service=service, config=ui_cfg)


def _get_shared_service() -> HardwareGPTService:
    """Return process-wide stateless backend coordinator (no user observations cached here)."""
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _build_service() -> HardwareGPTService:
        return HardwareGPTService()

    return _build_service()


def main() -> None:
    """Streamlit script entrypoint invoked by hardwaregpt-ui / hardwaregpt --ui."""
    import streamlit as st

    st.set_page_config(
        page_title="HardwareGPT — Linux Hardware Assistant",
        page_icon=HARDWAREGPT_FAVICON_DATA_URI,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    service = _get_shared_service()
    run_app_with_service(service, st_module=st, config=service.ui_config, inject_css=True)


if __name__ == "__main__":
    main()
