"""Structured, privacy-preserving security audit logger.

Records only approved metadata:
- timestamp_utc
- approved tool identifier (or sanitized placeholder for unknown IDs)
- execution status
- execution duration (ms)
- sanitized error category
- sanitized security policy rejection reason

Persistent disk logging is disabled by default; events stay in a bounded
in-memory ring buffer unless an explicit ``persist_path`` is supplied.
"""

from __future__ import annotations

import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

AuditStatus = Literal[
    "allowed",
    "succeeded",
    "rejected",
    "failed",
    "unavailable",
    "permission_denied",
]

_MAX_REASON_LEN = 160
_SAFE_TOOL_ID_RE = re.compile(r"^[a-z0-9_]{1,64}$")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_MAC_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(serial|uuid|mac|asset|password|passwd|secret|token|api[_-]?key|ssh[_-]?key|authorization)\b\s*[:=]\s*\S+"
)
_WIN_MOUNT_RE = re.compile(r"(?i)(?:/mnt/[a-z]/\S+|\\\\wsl(?:\.localhost)?\\\S+)")


class SecurityAuditEvent(BaseModel):
    """Immutable structured security audit record."""

    model_config = ConfigDict(frozen=True)

    timestamp_utc: datetime
    tool_id: str
    status: AuditStatus
    duration_ms: float | None = None
    error_category: str | None = None
    rejection_reason: str | None = None


def sanitize_audit_tool_id(raw_tool_id: object, *, approved_ids: set[str] | frozenset[str] | None = None) -> str:
    """Return approved tool_id or a safe fixed placeholder without untrusted content."""
    if not isinstance(raw_tool_id, str):
        return "<invalid_tool_id>"
    if approved_ids is not None:
        return raw_tool_id if raw_tool_id in approved_ids else "<unregistered_tool>"
    if _SAFE_TOOL_ID_RE.match(raw_tool_id):
        return raw_tool_id
    return "<invalid_tool_id>"


def sanitize_audit_text(raw: str | None, *, max_len: int = _MAX_REASON_LEN) -> str | None:
    """Scrub potentially sensitive tokens and bound length for audit strings."""
    if raw is None:
        return None
    single_line = " ".join(str(raw).replace("\r", " ").replace("\n", " ").split())
    if not single_line:
        return None
    scrubbed = _UUID_RE.sub("[REDACTED_UUID]", single_line)
    scrubbed = _MAC_RE.sub("[REDACTED_MAC]", scrubbed)
    scrubbed = _WIN_MOUNT_RE.sub("[REDACTED_PATH]", scrubbed)
    scrubbed = _SECRET_KV_RE.sub(r"\1=[REDACTED]", scrubbed)
    if len(scrubbed) > max_len:
        return scrubbed[: max_len - 3] + "..."
    return scrubbed


class SecurityAuditLogger:
    """In-memory bounded security audit logger with optional explicit persistence."""

    def __init__(
        self,
        *,
        max_events: int = 256,
        persist_path: Path | None = None,
        approved_tool_ids: frozenset[str] | None = None,
    ) -> None:
        if max_events <= 0 or max_events > 10_000:
            raise ValueError("max_events must be in [1, 10000]")
        self._events: deque[SecurityAuditEvent] = deque(maxlen=max_events)
        self._persist_path = persist_path
        self._approved_tool_ids = approved_tool_ids

    @property
    def events(self) -> tuple[SecurityAuditEvent, ...]:
        """Return an immutable snapshot of recorded audit events."""
        return tuple(self._events)

    def clear(self) -> None:
        """Clear in-memory audit events."""
        self._events.clear()

    def record(
        self,
        *,
        tool_id: object,
        status: AuditStatus,
        duration_ms: float | None = None,
        error_category: str | None = None,
        rejection_reason: str | None = None,
    ) -> SecurityAuditEvent:
        """Create, store, and optionally persist a sanitized audit event."""
        event = SecurityAuditEvent(
            timestamp_utc=datetime.now(timezone.utc),
            tool_id=sanitize_audit_tool_id(
                tool_id,
                approved_ids=self._approved_tool_ids,
            ),
            status=status,
            duration_ms=round(duration_ms, 3) if duration_ms is not None else None,
            error_category=sanitize_audit_text(error_category, max_len=64),
            rejection_reason=sanitize_audit_text(rejection_reason, max_len=_MAX_REASON_LEN),
        )
        self._events.append(event)

        if self._persist_path is not None:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._persist_path, "a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")

        return event
