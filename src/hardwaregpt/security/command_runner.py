"""Secure command execution engine with strict allow-listing.

Security invariants enforced by this module:
1. Only pre-registered symbolic command IDs in ``ALLOWED_COMMANDS`` or
   ``OPTIONAL_COMMANDS`` may run.
2. No runtime user arguments, shell strings, pipes, or redirects are accepted.
3. Executables must use normalized absolute paths in trusted system directories
   (``/usr/bin/`` or ``/bin/``) or appear in ``EXPLICITLY_APPROVED_EXECUTABLES``.
   Arbitrary ``/usr/sbin`` binaries are never permitted.
4. ``subprocess.run`` is always invoked with ``shell=False``.
5. Every command runs with an explicit, bounded timeout, bounded output size,
   and sanitized environment.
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
EXPLICITLY_APPROVED_EXECUTABLES: frozenset[str] = frozenset(
    {
        "/usr/sbin/dmidecode",
        "/usr/lib/wsl/lib/nvidia-smi",
    }
)
DEFAULT_TIMEOUT_SECONDS: float = 5.0
MAX_TIMEOUT_SECONDS: float = 30.0
DEFAULT_MAX_OUTPUT_BYTES: int = 1_048_576  # 1 MiB
MAX_ALLOWED_OUTPUT_BYTES: int = 4_194_304  # 4 MiB
FORBIDDEN_ARG_CHARS: tuple[str, ...] = ("\x00", "\n", "\r")


class CommandSecurityError(ValueError):
    """Raised when a command fails allow-list or path validation."""


class CommandExecutionError(RuntimeError):
    """Raised when an allow-listed command fails during execution."""


class CommandTimeoutError(CommandExecutionError):
    """Raised when an allow-listed command exceeds its execution timeout."""


class CommandOutputLimitError(CommandExecutionError):
    """Raised when an allow-listed command output exceeds the byte limit."""


class CommandUnavailableError(CommandExecutionError):
    """Raised when an optional allow-listed binary is not installed or accessible."""


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Immutable definition of an allow-listed read-only Linux command."""

    command_id: str
    executable: str
    fixed_args: tuple[str, ...]
    description: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    optional: bool = False
    may_contain_sensitive_output: bool = False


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
    "lspci_vmm": CommandSpec(
        command_id="lspci_vmm",
        executable="/usr/bin/lspci",
        fixed_args=("-vmm", "-nn"),
        description="Machine-readable PCI device listing with numeric IDs.",
    ),
    "lshw_json": CommandSpec(
        command_id="lshw_json",
        executable="/usr/bin/lshw",
        fixed_args=("-json", "-quiet", "-C", "system", "-C", "bus", "-C", "memory", "-C", "display"),
        description="Scoped JSON hardware inventory for system, bus, memory, and display.",
        timeout_seconds=10.0,
        may_contain_sensitive_output=True,
    ),
}

OPTIONAL_COMMANDS: dict[str, CommandSpec] = {
    "dmidecode_bios": CommandSpec(
        command_id="dmidecode_bios",
        executable="/usr/sbin/dmidecode",
        fixed_args=("-t", "bios"),
        description="SMBIOS BIOS information (requires /dev/mem read permission).",
        optional=True,
        may_contain_sensitive_output=True,
    ),
    "dmidecode_baseboard": CommandSpec(
        command_id="dmidecode_baseboard",
        executable="/usr/sbin/dmidecode",
        fixed_args=("-t", "baseboard"),
        description="SMBIOS baseboard information (requires /dev/mem read permission).",
        optional=True,
        may_contain_sensitive_output=True,
    ),
    "dmidecode_memory": CommandSpec(
        command_id="dmidecode_memory",
        executable="/usr/sbin/dmidecode",
        fixed_args=("-t", "memory"),
        description="SMBIOS physical memory array and DIMM slot information.",
        optional=True,
        may_contain_sensitive_output=True,
    ),
    "nvidia_smi_bin": CommandSpec(
        command_id="nvidia_smi_bin",
        executable="/usr/bin/nvidia-smi",
        fixed_args=(
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ),
        description="Non-identifying NVIDIA GPU summary via /usr/bin/nvidia-smi.",
        optional=True,
    ),
    "nvidia_smi_wsl": CommandSpec(
        command_id="nvidia_smi_wsl",
        executable="/usr/lib/wsl/lib/nvidia-smi",
        fixed_args=(
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ),
        description="Non-identifying NVIDIA GPU summary via WSL CUDA bridge.",
        optional=True,
    ),
}


def _is_trusted_executable(executable: str) -> bool:
    return (
        executable.startswith(TRUSTED_EXECUTABLE_PREFIXES)
        or executable in EXPLICITLY_APPROVED_EXECUTABLES
    )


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

    if not _is_trusted_executable(spec.executable):
        raise CommandSecurityError(
            f"Executable is not in trusted prefixes {TRUSTED_EXECUTABLE_PREFIXES} "
            f"or explicitly approved executables: {spec.executable!r}"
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

    if spec.max_output_bytes <= 0 or spec.max_output_bytes > MAX_ALLOWED_OUTPUT_BYTES:
        raise CommandSecurityError(
            f"max_output_bytes must be in (0, {MAX_ALLOWED_OUTPUT_BYTES}], got {spec.max_output_bytes}"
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
        optional_allowlist: Mapping[str, CommandSpec] | None = None,
        verify_executables: bool = True,
    ) -> None:
        self._required_allowlist: dict[str, CommandSpec] = dict(
            ALLOWED_COMMANDS if allowlist is None else allowlist
        )
        self._optional_allowlist: dict[str, CommandSpec] = (
            dict(OPTIONAL_COMMANDS)
            if (allowlist is None and optional_allowlist is None)
            else dict(optional_allowlist or {})
        )

        overlap = set(self._required_allowlist).intersection(self._optional_allowlist)
        if overlap:
            raise CommandSecurityError(f"Duplicate command IDs across allow-lists: {sorted(overlap)}")

        self._verify_executables = verify_executables
        self._sanitized_env: dict[str, str] = {
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "LANG": "C",
        }

        for key, spec in self._required_allowlist.items():
            if key != spec.command_id:
                raise CommandSecurityError(
                    f"Allow-list key {key!r} does not match spec.command_id {spec.command_id!r}"
                )
            validate_command_spec(spec, check_filesystem=verify_executables)

        for key, spec in self._optional_allowlist.items():
            if key != spec.command_id:
                raise CommandSecurityError(
                    f"Allow-list key {key!r} does not match spec.command_id {spec.command_id!r}"
                )
            validate_command_spec(spec, check_filesystem=False)

        self._allowlist: dict[str, CommandSpec] = {
            **self._required_allowlist,
            **self._optional_allowlist,
        }

    @property
    def allowed_command_ids(self) -> tuple[str, ...]:
        """Return the tuple of required allow-listed command IDs."""
        return tuple(self._required_allowlist.keys())

    @property
    def optional_command_ids(self) -> tuple[str, ...]:
        """Return the tuple of optional allow-listed command IDs."""
        return tuple(self._optional_allowlist.keys())

    def get_spec(self, command_id: str) -> CommandSpec:
        """Retrieve a validated CommandSpec or raise CommandSecurityError."""
        if not isinstance(command_id, str) or command_id not in self._allowlist:
            raise CommandSecurityError(
                f"Command {command_id!r} is not in the allow-list."
            )
        return self._allowlist[command_id]

    def is_available(self, command_id: str) -> bool:
        """Check whether an allow-listed command exists and is executable."""
        spec = self.get_spec(command_id)
        try:
            validate_command_spec(spec, check_filesystem=True)
            return True
        except CommandSecurityError:
            return False

    def run(
        self,
        command_id: str,
        *,
        timeout_seconds: float | None = None,
        max_output_bytes: int | None = None,
    ) -> CommandResult:
        """Run an allow-listed command with shell=False, bounded output, and timeout."""
        spec = self.get_spec(command_id)
        validate_command_spec(spec, check_filesystem=False)

        if self._verify_executables:
            exe_path = Path(spec.executable)
            if not exe_path.exists() or not exe_path.is_file() or not os.access(spec.executable, os.X_OK):
                if spec.optional:
                    raise CommandUnavailableError(
                        f"Optional allow-listed command {spec.command_id!r} is unavailable on this host."
                    )
                validate_command_spec(spec, check_filesystem=True)

        effective_timeout = (
            spec.timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        if effective_timeout <= 0 or effective_timeout > MAX_TIMEOUT_SECONDS:
            raise CommandSecurityError(
                f"timeout_seconds must be in (0, {MAX_TIMEOUT_SECONDS}], got {effective_timeout}"
            )

        effective_max_bytes = (
            spec.max_output_bytes if max_output_bytes is None else max_output_bytes
        )
        if effective_max_bytes <= 0 or effective_max_bytes > MAX_ALLOWED_OUTPUT_BYTES:
            raise CommandSecurityError(
                f"max_output_bytes must be in (0, {MAX_ALLOWED_OUTPUT_BYTES}], got {effective_max_bytes}"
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
        except PermissionError as exc:
            raise CommandExecutionError(
                f"Permission denied executing {spec.command_id!r}."
            ) from exc
        except OSError as exc:
            raise CommandExecutionError(
                f"Failed to execute {spec.command_id!r} ({spec.executable}): {exc}"
            ) from exc

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)

        stdout_bytes = len(completed.stdout.encode("utf-8", errors="replace"))
        stderr_bytes = len(completed.stderr.encode("utf-8", errors="replace"))
        if stdout_bytes > effective_max_bytes or stderr_bytes > effective_max_bytes:
            raise CommandOutputLimitError(
                f"Command {spec.command_id!r} output exceeded {effective_max_bytes} byte limit."
            )

        if completed.returncode != 0:
            if spec.may_contain_sensitive_output:
                raise CommandExecutionError(
                    f"Command {spec.command_id!r} exited with code {completed.returncode}"
                )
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
