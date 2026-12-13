"""Least-privilege execution policy for HardwareGPT Phase 3.

Explicit permission categories:
1. ``unprivileged_read_only``: Standard unprivileged Linux hardware reads
   (``lscpu``, ``free``, ``lsblk``, ``df``, ``lspci``, unprivileged ``lshw``,
   approved ``/sys/class/dmi/id/*`` attributes, ``/dev/dxg`` presence check).
2. ``restricted_privileged``: Hardware telemetry that typically requires
   elevated permissions (e.g., ``/usr/sbin/dmidecode`` reading ``/dev/mem``).
   In Phase 3, no privilege escalation (``sudo``, setuid, or privileged helper)
   is permitted; unprivileged attempts fail cleanly with a structured
   ``permission_denied`` or ``unavailable`` response.
3. ``prohibited``: Arbitrary command execution, shell invocation, ``sudo``,
   running as root, modifying system configuration, or reading serial numbers,
   UUIDs, MAC addresses, credentials, SSH keys, or user documents.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

PermissionCategory = Literal[
    "unprivileged_read_only",
    "restricted_privileged",
    "prohibited",
]


class PrivilegeViolationError(PermissionError):
    """Raised when an operation violates least-privilege execution rules."""


@dataclass(frozen=True, slots=True)
class PrivilegeDecision:
    """Result of evaluating a requested operation against the privilege policy."""

    allowed: bool
    category: PermissionCategory
    escalate_requested: bool
    reason: str


class PrivilegePolicy:
    """Enforces unprivileged execution and rejects privilege escalation in Phase 3."""

    def __init__(self, *, reject_root_process: bool = True) -> None:
        self._reject_root_process = reject_root_process

    @staticmethod
    def is_running_as_root() -> bool:
        """Return True if the current effective UID is 0 on POSIX systems."""
        geteuid = getattr(os, "geteuid", None)
        return bool(geteuid is not None and geteuid() == 0)

    def ensure_unprivileged_process(self) -> None:
        """Refuse execution if running as root when root rejection is enabled."""
        if self._reject_root_process and self.is_running_as_root():
            raise PrivilegeViolationError(
                "HardwareGPT Phase 3 must run as an unprivileged user, not root."
            )

    def authorize(
        self,
        category: PermissionCategory,
        *,
        elevation_requested: bool = False,
    ) -> PrivilegeDecision:
        """Evaluate whether a tool category may proceed under Phase 3 policy."""
        self.ensure_unprivileged_process()

        if elevation_requested:
            return PrivilegeDecision(
                allowed=False,
                category="prohibited",
                escalate_requested=True,
                reason="Privilege escalation (sudo/setuid/root helper) is prohibited in Phase 3.",
            )

        if category == "prohibited":
            return PrivilegeDecision(
                allowed=False,
                category="prohibited",
                escalate_requested=False,
                reason="Operation is classified as prohibited by security policy.",
            )

        if category == "restricted_privileged":
            return PrivilegeDecision(
                allowed=True,
                category="restricted_privileged",
                escalate_requested=False,
                reason=(
                    "Permitted only as non-escalating unprivileged read; "
                    "privileged fields degrade to unavailable/permission_denied."
                ),
            )

        return PrivilegeDecision(
            allowed=True,
            category="unprivileged_read_only",
            escalate_requested=False,
            reason="Authorized under unprivileged_read_only policy.",
        )

    @staticmethod
    def describe_policy() -> dict[str, str]:
        """Return a static summary of Phase 3 permission categories."""
        return {
            "unprivileged_read_only": "Allowed unprivileged read-only inspection via allow-listed tools.",
            "restricted_privileged": "Non-escalating read attempt only; no sudo/root escalation allowed.",
            "prohibited": "Always rejected (sudo, shells, arbitrary commands, serials/UUIDs/MACs/secrets).",
        }
