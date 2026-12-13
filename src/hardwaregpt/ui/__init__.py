"""HardwareGPT Phase 8 local Streamlit presentation layer."""

from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.services import DashboardObservationBundle, HardwareGPTService, OllamaHealthSnapshot

__all__ = [
    "DashboardObservationBundle",
    "HardwareGPTService",
    "OllamaHealthSnapshot",
    "UIConfig",
]
