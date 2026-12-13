"""Validated configuration and security defaults for the HardwareGPT Phase 8 UI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class UIConfig(BaseModel):
    """Strict, loopback-only local Streamlit UI and memory budget configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bind_address: Literal["127.0.0.1"] = "127.0.0.1"
    port: int = Field(default=8501, ge=1024, le=65535)
    headless: Literal[True] = True
    enable_cors: Literal[True] = True
    enable_xsrf_protection: Literal[True] = True
    gather_usage_stats: Literal[False] = False
    dynamic_stale_seconds: float = Field(default=60.0, gt=5.0, le=600.0)
    ollama_status_cache_seconds: float = Field(default=15.0, gt=1.0, le=120.0)
    max_display_turns: int = Field(default=8, ge=1, le=16)
    max_display_bytes: int = Field(default=32_768, ge=1024, le=65_536)
    max_dashboard_state_bytes: int = Field(default=131_072, ge=8192, le=262_144)

    @model_validator(mode="after")
    def _validate_combined_budget(self) -> UIConfig:
        if self.max_dashboard_state_bytes < self.max_display_bytes:
            raise ValueError("max_dashboard_state_bytes must be >= max_display_bytes.")
        return self
