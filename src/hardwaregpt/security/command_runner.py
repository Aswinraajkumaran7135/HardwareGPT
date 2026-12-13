"""Secure command execution engine with strict allow-listing.

Security invariants enforced by this module:
1. Only pre-registered symbolic command IDs in ``ALLOWED_COMMANDS`` may run.
2. No runtime user arguments, shell strings, pipes, or redirects are accepted.
3. Executables must use normalized absolute paths in trusted system directories
   (``/usr/bin`` or ``/bin``) and are verified to exist and be executable.
4. ``subprocess.run`` is always invoked with ``shell=False``.
5. Every command runs with an explicit, bounded timeout and sanitized environment.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hardwaregpt.models import CommandResult

TRUSTED_EXECUTABLE_PREFIXES: tuple[str, ...] = ("/usr/bin/", "/bin/")
DEFAULT_TIMEOUT_SECONDS: float = 5.0
MAX_TIMEOUT_SECONDS: float = 30.0
FORBIDDEN_ARG_CHARS: tuple[str, ...] = ("\x00", "\n", "\r")


class CommandSecurityError(ValueError):
    """Raised when a command fails allow-list or path validation."""


class CommandExecutionError(RuntimeError):
    """Raised when an allow-listed command fails during execution."""


class CommandTimeoutError(CommandExecutionError):
    """Raised when an allow-listed command exceeds its execution timeout."""


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Immutable definition of an allow-listed read-only Linux command."""

    command_id: str
    executable: str
    fixed_args: tuple[str, ...]
    description: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


ALLOWED_COMMANDS: dict[str, CommandSpec] = {
    "uname_all": CommandSpec(
        command_id="uname_all",
        executable="/usr/bin/uname",
        fixed_args=("-a",),
        description="Kernel name, hostname, release, version, and machine architecture.",
    ),
    "proc_version": CommandSpec(
        command_id="proc_version",
        executable="/usr/bin/cat",
        fixed_args=("/proc/version",),
        description="Linux kernel version string from /proc/version.",
    ),
    "lscpu_json": CommandSpec(
        command_id="lscpu_json",
        executable="/usr/bin/lscpu",
        fixed_args=("-J",),
        description="Structured CPU architecture and topology metadata.",
    ),
    "free_bytes": CommandSpec(
        command_id="free_bytes",
        executable="/usr/bin/free",
        fixed_args=("-b",),
        description="Memory and swap statistics in bytes.",
    ),
    "lsblk_json": CommandSpec(
        command_id="lsblk_json",
        executable="/usr/bin/lsblk",
        fixed_args=("-J", "-b", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,TRAN"),
        description="Structured block device listing in bytes.",
    ),
    "df_bytes": CommandSpec(
        command_id="df_bytes",
        executable="/usr/bin/df",
        fixed_args=("-B1", "-P"),
        description="POSIX-formatted filesystem usage in 1-byte blocks.",
    ),
}


def validate_command_spec(
    spec: CommandSpec,
    *,
    check_filesystem: bool = True,
) -> None:
    """Validate that a CommandSpec satisfies all security invariants."""
    if not spec.command_id or not spec.command_id.replace("_", "").isalnum():
        raise CommandSecurityError(f"Invalid command_id: {spec.command_id!r}")

    if not spec.executable or not os.path.isabs(spec.executable):
        raise CommandSecurityError(
            f"Executable must be an absolute path: {spec.executable!r}"
        )

    if any(ch in spec.executable for ch in FORBIDDEN_ARG_CHARS):
        raise CommandSecurityError("Executable path contains forbidden control characters.")

    raw_parts = Path(spec.executable).parts
    if ".." in raw_parts:
        raise CommandSecurityError(
            f"Executable path must not contain traversal segments: {spec.executable!r}"
        )

    if not spec.executable.startswith(TRUSTED_EXECUTABLE_PREFIXES):
        raise CommandSecurityError(
            f"Executable must reside under {TRUSTED_EXECUTABLE_PREFIXES}: {spec.executable!r}"
        )

    if not isinstance(spec.fixed_args, tuple):
        raise CommandSecurityError("fixed_args must be an immutable tuple of strings.")

    for arg in spec.fixed_args:
        if not isinstance(arg, str) or any(ch in arg for ch in FORBIDDEN_ARG_CHARS):
            raise CommandSecurityError(f"Invalid fixed argument in {spec.command_id!r}: {arg!r}")

    if spec.timeout_seconds <= 0 or spec.timeout_seconds > MAX_TIMEOUT_SECONDS:
        raise CommandSecurityError(
            f"timeout_seconds must be in (0, {MAX_TIMEOUT_SECONDS}], got {spec.timeout_seconds}"
        )

    if check_filesystem:
        exe_path = Path(spec.executable)
        if not exe_path.exists() or not exe_path.is_file():
            raise CommandSecurityError(
                f"Allow-listed executable does not exist or is not a file: {spec.executable!r}"
            )
        if not os.access(spec.executable, os.X_OK):
            raise CommandSecurityError(
                f"Allow-listed executable is not executable: {spec.executable!r}"
            )


class CommandRunner:
    """Executes only allow-listed Linux commands with shell=False and timeouts."""

    def __init__(
        self,
        allowlist: Mapping[str, CommandSpec] | None = None,
        *,
        verify_executables: bool = True,
    ) -> None:
        self._allowlist: dict[str, CommandSpec] = dict(
            ALLOWED_COMMANDS if allowlist is None else allowlist
        )
        self._verify_executables = verify_executables
        self._sanitized_env: dict[str, str] = {
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "LANG": "C",
        }
        for key, spec in self._allowlist.items():
            if key != spec.command_id:
                raise CommandSecurityError(
                    f"Allow-list key {key!r} does not match spec.command_id {spec.command_id!r}"
                )
            validate_command_spec(spec, check_filesystem=verify_executables)

    @property
    def allowed_command_ids(self) -> tuple[str, ...]:
        """Return the tuple of registered allow-listed command IDs."""
        return tuple(self._allowlist.keys())

    def get_spec(self, command_id: str) -> CommandSpec:
        """Retrieve a validated CommandSpec or raise CommandSecurityError."""
        if not isinstance(command_id, str) or command_id not in self._allowlist:
            raise CommandSecurityError(
                f"Command {command_id!r} is not in the allow-list."
            )
        return self._allowlist[command_id]

    def run(
        self,
        command_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> CommandResult:
        """Run an allow-listed command with shell=False and strict timeout enforcement."""
        spec = self.get_spec(command_id)
        validate_command_spec(spec, check_filesystem=self._verify_executables)

        effective_timeout = (
            spec.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        if effective_timeout <= 0 or effective_timeout > MAX_TIMEOUT_SECONDS:
            raise CommandSecurityError(
                f"timeout_seconds must be in (0, {MAX_TIMEOUT_SECONDS}], got {effective_timeout}"
            )

        argv = [spec.executable, *spec.fixed_args]
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                env=self._sanitized_env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CommandTimeoutError(
                f"Command {spec.command_id!r} timed out after {effective_timeout:.2f}s"
            ) from exc
        except OSError as exc:
            raise CommandExecutionError(
                f"Failed to execute {spec.command_id!r} ({spec.executable}): {exc}"
            ) from exc

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)

        if completed.returncode != 0:
            stderr_preview = completed.stderr.strip() or "<no stderr>"
            raise CommandExecutionError(
                f"Command {spec.command_id!r} exited with code {completed.returncode}: {stderr_preview}"
            )

        return CommandResult(
            command_id=spec.command_id,
            executable=spec.executable,
            args=spec.fixed_args,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_ms=duration_ms,
        )
