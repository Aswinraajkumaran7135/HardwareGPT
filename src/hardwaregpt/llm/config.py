"""Validated configuration for local Ollama LLM inference (Phase 5)."""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

APPROVED_LOOPBACK_HOST: str = "127.0.0.1"
APPROVED_OLLAMA_PORT: int = 11434

_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")
_KEEP_ALIVE_RE = re.compile(r"^\d{1,5}[smh]$")


def _reject_bool_and_nonfinite_float(val: object, *, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(f"{field_name} cannot be NaN or Infinity.")
    return fval


def _reject_bool_int(val: object, *, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} must be an exact integer.")
    return val


def validate_local_ollama_endpoint(endpoint: str) -> str:
    """Ensure endpoint is strictly http://127.0.0.1:11434 with no credentials/query/path."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("Endpoint must be a non-empty URL string.")
    if any(ch in endpoint for ch in ("\x00", "\n", "\r", " ")):
        raise ValueError("Endpoint contains forbidden characters.")

    parts = urlsplit(endpoint)
    if parts.scheme != "http":
        raise ValueError("Only local 'http' scheme is permitted for Ollama endpoint.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URL credentials are not permitted in Ollama endpoint.")
    if parts.hostname != APPROVED_LOOPBACK_HOST:
        raise ValueError(
            f"Endpoint host must be literal loopback IP {APPROVED_LOOPBACK_HOST!r} "
            f"(DNS hostnames and remote hosts are rejected), got {parts.hostname!r}."
        )
    if parts.port != APPROVED_OLLAMA_PORT:
        raise ValueError(
            f"Endpoint port must be {APPROVED_OLLAMA_PORT}, got {parts.port!r}."
        )
    if parts.path not in ("", "/"):
        raise ValueError("Endpoint must not contain a custom base path.")
    if parts.query or parts.fragment:
        raise ValueError("Endpoint must not contain query strings or fragments.")

    return f"http://{APPROVED_LOOPBACK_HOST}:{APPROVED_OLLAMA_PORT}"


class LLMConfig(BaseModel):
    """Conservative, security-bounded configuration for local Ollama inference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = "qwen2.5:3b"
    endpoint: str = f"http://{APPROVED_LOOPBACK_HOST}:{APPROVED_OLLAMA_PORT}"
    temperature: float = 0.1
    num_ctx: int = 4096
    num_predict: int = 512
    connect_timeout_s: float = 5.0
    generation_timeout_s: float = 120.0
    max_request_bytes: int = 32_768
    max_response_bytes: int = 131_072
    max_concurrent_requests: int = 1
    seed: int | None = 42
    keep_alive: str | int = "0s"

    @field_validator("model")
    @classmethod
    def _validate_model(cls, val: str) -> str:
        if not isinstance(val, str) or ".." in val or not _MODEL_NAME_RE.match(val):
            raise ValueError(f"Invalid Ollama model tag: {val!r}")
        return val

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, val: str) -> str:
        return validate_local_ollama_endpoint(val)

    @field_validator("temperature", mode="before")
    @classmethod
    def _validate_temperature(cls, val: object) -> float:
        fval = _reject_bool_and_nonfinite_float(val, field_name="temperature")
        if fval < 0.0 or fval > 1.0:
            raise ValueError("temperature must be in [0.0, 1.0].")
        return fval

    @field_validator("connect_timeout_s", mode="before")
    @classmethod
    def _validate_connect_timeout(cls, val: object) -> float:
        fval = _reject_bool_and_nonfinite_float(val, field_name="connect_timeout_s")
        if fval < 0.5 or fval > 30.0:
            raise ValueError("connect_timeout_s must be in [0.5, 30.0].")
        return fval

    @field_validator("generation_timeout_s", mode="before")
    @classmethod
    def _validate_generation_timeout(cls, val: object) -> float:
        fval = _reject_bool_and_nonfinite_float(val, field_name="generation_timeout_s")
        if fval < 1.0 or fval > 600.0:
            raise ValueError("generation_timeout_s must be in [1.0, 600.0].")
        return fval

    @field_validator("num_ctx", mode="before")
    @classmethod
    def _validate_num_ctx(cls, val: object) -> int:
        ival = _reject_bool_int(val, field_name="num_ctx")
        if ival < 512 or ival > 32_768:
            raise ValueError("num_ctx must be in [512, 32768].")
        return ival

    @field_validator("num_predict", mode="before")
    @classmethod
    def _validate_num_predict(cls, val: object) -> int:
        ival = _reject_bool_int(val, field_name="num_predict")
        if ival < 16 or ival > 4096:
            raise ValueError("num_predict must be in [16, 4096].")
        return ival

    @field_validator("max_request_bytes", mode="before")
    @classmethod
    def _validate_max_request_bytes(cls, val: object) -> int:
        ival = _reject_bool_int(val, field_name="max_request_bytes")
        if ival < 1024 or ival > 262_144:
            raise ValueError("max_request_bytes must be in [1024, 262144].")
        return ival

    @field_validator("max_response_bytes", mode="before")
    @classmethod
    def _validate_max_response_bytes(cls, val: object) -> int:
        ival = _reject_bool_int(val, field_name="max_response_bytes")
        if ival < 1024 or ival > 1_048_576:
            raise ValueError("max_response_bytes must be in [1024, 1048576].")
        return ival

    @field_validator("max_concurrent_requests", mode="before")
    @classmethod
    def _validate_max_concurrent(cls, val: object) -> int:
        ival = _reject_bool_int(val, field_name="max_concurrent_requests")
        if ival < 1 or ival > 2:
            raise ValueError("max_concurrent_requests must be in [1, 2].")
        return ival

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, val: object) -> int | None:
        if val is None:
            return None
        ival = _reject_bool_int(val, field_name="seed")
        if ival < 0 or ival > 2_147_483_647:
            raise ValueError("seed must be in [0, 2147483647].")
        return ival

    @field_validator("keep_alive", mode="before")
    @classmethod
    def _validate_keep_alive(cls, val: object) -> str | int:
        if isinstance(val, bool):
            raise ValueError("keep_alive cannot be a boolean.")
        if isinstance(val, int):
            if val != 0:
                raise ValueError("Integer keep_alive is only valid as 0 (unload immediately).")
            return val
        if isinstance(val, str) and _KEEP_ALIVE_RE.match(val):
            return val
        raise ValueError("keep_alive must be 0 or duration string like '0s', '5m', '1h'.")

    @model_validator(mode="after")
    def _validate_budget_relation(self) -> LLMConfig:
        if self.num_predict >= self.num_ctx:
            raise ValueError("num_predict must be strictly less than num_ctx.")
        return self
