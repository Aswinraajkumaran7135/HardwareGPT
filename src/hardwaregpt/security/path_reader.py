"""Approved read-only hardware filesystem path reader.

Security invariants enforced by this module:
1. Only fixed symbolic ``path_id`` entries in ``APPROVED_HARDWARE_PATHS`` may be accessed.
2. Paths containing sensitive hardware identifiers (serial, UUID, MAC, asset) are forbidden.
3. Legitimate sysfs symlinks (e.g. ``/sys/class/dmi/id/...`` -> ``/sys/devices/virtual/dmi/id/...``)
   are resolved via ``realpath`` and verified to stay within approved roots and retain
   the expected attribute filename.
4. Once resolved, path opening traverses each canonical directory component with
   ``O_NOFOLLOW | O_DIRECTORY`` via ``dir_fd`` and checks ``os.fstat(fd)`` regular-file
   metadata. Note: on mutable user-writable trees, directory renames remain a kernel-level
   TOCTOU consideration; production sysfs directories are kernel-managed and root-owned.
5. Reads are strictly bounded to ``MAX_SYSFS_READ_BYTES``.
6. Device nodes such as ``/dev/dxg`` support presence/character-device checks only and are
   never opened or read.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MAX_SYSFS_READ_BYTES: int = 4096
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("serial", "uuid", "asset", "mac")

PathAccessKind = Literal["text", "device_presence"]
PathReadStatus = Literal["available", "missing", "permission_denied", "error"]


class PathSecurityError(ValueError):
    """Raised when a path ID or path specification violates security constraints."""


@dataclass(frozen=True, slots=True)
class ApprovedPathSpec:
    """Immutable specification of an approved hardware information path."""

    path_id: str
    path: str
    kind: PathAccessKind
    allowed_resolved_roots: tuple[str, ...]
    max_bytes: int = MAX_SYSFS_READ_BYTES


@dataclass(frozen=True, slots=True)
class PathReadResult:
    """Outcome of checking or reading an approved hardware path."""

    path_id: str
    status: PathReadStatus
    value: str | None = None
    exists: bool = False
    error_reason: str | None = None


APPROVED_HARDWARE_PATHS: dict[str, ApprovedPathSpec] = {
    "dmi_board_vendor": ApprovedPathSpec(
        path_id="dmi_board_vendor",
        path="/sys/class/dmi/id/board_vendor",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_board_name": ApprovedPathSpec(
        path_id="dmi_board_name",
        path="/sys/class/dmi/id/board_name",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_board_version": ApprovedPathSpec(
        path_id="dmi_board_version",
        path="/sys/class/dmi/id/board_version",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_sys_vendor": ApprovedPathSpec(
        path_id="dmi_sys_vendor",
        path="/sys/class/dmi/id/sys_vendor",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_product_name": ApprovedPathSpec(
        path_id="dmi_product_name",
        path="/sys/class/dmi/id/product_name",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_bios_vendor": ApprovedPathSpec(
        path_id="dmi_bios_vendor",
        path="/sys/class/dmi/id/bios_vendor",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_bios_version": ApprovedPathSpec(
        path_id="dmi_bios_version",
        path="/sys/class/dmi/id/bios_version",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "dmi_bios_date": ApprovedPathSpec(
        path_id="dmi_bios_date",
        path="/sys/class/dmi/id/bios_date",
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id", "/sys/class/dmi/id"),
    ),
    "wsl_dxg_device": ApprovedPathSpec(
        path_id="wsl_dxg_device",
        path="/dev/dxg",
        kind="device_presence",
        allowed_resolved_roots=("/dev",),
    ),
}


def validate_approved_path_spec(spec: ApprovedPathSpec) -> None:
    """Validate an ApprovedPathSpec against security invariants."""
    if not spec.path_id or not spec.path_id.replace("_", "").isalnum():
        raise PathSecurityError(f"Invalid path_id: {spec.path_id!r}")

    if not spec.path or not os.path.isabs(spec.path):
        raise PathSecurityError(f"Approved path must be absolute: {spec.path!r}")

    if "\x00" in spec.path or ".." in Path(spec.path).parts:
        raise PathSecurityError(f"Unsafe path segments in {spec.path!r}")

    lower_path = spec.path.lower()
    if any(token in lower_path for token in FORBIDDEN_PATH_TOKENS):
        raise PathSecurityError(
            f"Sensitive hardware identifier path is forbidden: {spec.path!r}"
        )

    if spec.max_bytes <= 0 or spec.max_bytes > 16384:
        raise PathSecurityError(
            f"max_bytes must be in (0, 16384], got {spec.max_bytes}"
        )

    if not spec.allowed_resolved_roots:
        raise PathSecurityError("allowed_resolved_roots cannot be empty.")


def _is_within_allowed_roots(resolved: Path, roots: tuple[str, ...]) -> bool:
    for root in roots:
        root_path = Path(root)
        try:
            resolved.relative_to(root_path)
            return True
        except ValueError:
            continue
    return False


def _nofollow_regular_file_opener(path: str, flags: int) -> int:
    """Open canonical path component-by-component without following symlinks."""
    resolved_path = Path(path)
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    file_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )

    parts = resolved_path.parts
    if not resolved_path.is_absolute() or len(parts) < 2:
        raise PathSecurityError("Target hardware path must be an absolute file path.")

    dir_fd = os.open(parts[0], dir_flags)
    try:
        for segment in parts[1:-1]:
            next_fd = os.open(segment, dir_flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd

        file_fd = os.open(parts[-1], file_flags, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)

    try:
        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathSecurityError("Target hardware path is not a regular file.")
    except Exception:
        os.close(file_fd)
        raise
    return file_fd


class ApprovedPathReader:
    """Reads only explicitly approved sysfs attributes and checks approved device nodes."""

    def __init__(
        self,
        approved_paths: Mapping[str, ApprovedPathSpec] | None = None,
    ) -> None:
        self._paths: dict[str, ApprovedPathSpec] = dict(
            APPROVED_HARDWARE_PATHS if approved_paths is None else approved_paths
        )
        for key, spec in self._paths.items():
            if key != spec.path_id:
                raise PathSecurityError(
                    f"Path key {key!r} does not match spec.path_id {spec.path_id!r}"
                )
            validate_approved_path_spec(spec)

    @property
    def approved_path_ids(self) -> tuple[str, ...]:
        """Return registered approved path identifiers."""
        return tuple(self._paths.keys())

    def get_spec(self, path_id: str) -> ApprovedPathSpec:
        """Look up a registered ApprovedPathSpec or raise PathSecurityError."""
        if not isinstance(path_id, str) or path_id not in self._paths:
            raise PathSecurityError(f"Path ID {path_id!r} is not in approved paths.")
        return self._paths[path_id]

    def check_device_presence(self, path_id: str) -> PathReadResult:
        """Check whether an approved device node (e.g. /dev/dxg) exists without reading it."""
        spec = self.get_spec(path_id)
        if spec.kind != "device_presence":
            raise PathSecurityError(
                f"Path ID {path_id!r} is not configured for device_presence checks."
            )

        target = Path(spec.path)
        try:
            st = os.stat(target)
        except FileNotFoundError:
            return PathReadResult(
                path_id=path_id,
                status="missing",
                exists=False,
                error_reason="Device node does not exist.",
            )
        except PermissionError:
            return PathReadResult(
                path_id=path_id,
                status="permission_denied",
                exists=False,
                error_reason="Permission denied inspecting device node.",
            )
        except OSError as exc:
            return PathReadResult(
                path_id=path_id,
                status="error",
                exists=False,
                error_reason=f"Unable to stat device node: {exc.__class__.__name__}",
            )

        resolved = Path(os.path.realpath(target))
        if not _is_within_allowed_roots(resolved, spec.allowed_resolved_roots):
            raise PathSecurityError(
                f"Resolved device path escaped allowed roots for {path_id!r}"
            )

        is_char_or_blk = stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode)
        return PathReadResult(
            path_id=path_id,
            status="available" if is_char_or_blk else "error",
            exists=is_char_or_blk,
            error_reason=None if is_char_or_blk else "Target exists but is not a device node.",
        )

    def read_text(self, path_id: str) -> PathReadResult:
        """Safely read bounded text from an approved sysfs hardware attribute."""
        spec = self.get_spec(path_id)
        if spec.kind != "text":
            raise PathSecurityError(
                f"Path ID {path_id!r} is a device_presence path and cannot be read."
            )

        target = Path(spec.path)
        try:
            if not os.path.lexists(target):
                return PathReadResult(
                    path_id=path_id,
                    status="missing",
                    exists=False,
                    error_reason="Hardware attribute path not present.",
                )

            resolved = Path(os.path.realpath(target))
            expected_name = target.name
            if not _is_within_allowed_roots(resolved, spec.allowed_resolved_roots):
                raise PathSecurityError(
                    f"Symlink target for {path_id!r} resolved outside approved sysfs roots."
                )
            if resolved.name != expected_name:
                raise PathSecurityError(
                    f"Symlink target filename mismatch for {path_id!r}."
                )
            if any(tok in str(resolved).lower() for tok in FORBIDDEN_PATH_TOKENS):
                raise PathSecurityError(
                    f"Resolved path for {path_id!r} references forbidden identifier."
                )

            with open(resolved, "rb", opener=_nofollow_regular_file_opener) as fh:
                raw_bytes = fh.read(spec.max_bytes + 1)
        except FileNotFoundError:
            return PathReadResult(
                path_id=path_id,
                status="missing",
                exists=False,
                error_reason="Hardware attribute path not present.",
            )
        except PermissionError:
            return PathReadResult(
                path_id=path_id,
                status="permission_denied",
                exists=True,
                error_reason="Permission denied reading hardware attribute.",
            )
        except OSError as exc:
            return PathReadResult(
                path_id=path_id,
                status="error",
                exists=False,
                error_reason=f"Failed reading hardware attribute: {exc.__class__.__name__}",
            )

        if len(raw_bytes) > spec.max_bytes:
            return PathReadResult(
                path_id=path_id,
                status="error",
                exists=True,
                error_reason=f"Attribute size exceeded {spec.max_bytes} byte limit.",
            )

        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return PathReadResult(
                path_id=path_id,
                status="missing",
                exists=True,
                value=None,
                error_reason="Hardware attribute is empty.",
            )

        return PathReadResult(
            path_id=path_id,
            status="available",
            value=text,
            exists=True,
        )
