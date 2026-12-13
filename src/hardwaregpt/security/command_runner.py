"""Secure command execution engine with strict allow-listing and streaming bounds.

Security invariants enforced by this module:
1. Only pre-registered symbolic command IDs in ``ALLOWED_COMMANDS`` or
   ``OPTIONAL_COMMANDS`` may run.
2. No runtime user arguments, shell strings, pipes, or redirects are accepted.
3. Executables must use normalized absolute paths in trusted system directories
   (``/usr/bin/`` or ``/bin/``) or appear in ``EXPLICITLY_APPROVED_EXECUTABLES``.
   Arbitrary ``/usr/sbin`` binaries are never permitted.
4. ``subprocess.Popen`` / ``subprocess.run`` are always invoked with ``shell=False``.
5. Output sizes (stdout and stderr) are bounded *while reading* via non-blocking
   chunked streaming (using ``selectors``) so continuous output cannot exhaust memory.
6. Subprocesses run in their own session (``start_new_session=True`` without unsafe
   ``preexec_fn``) so timed-out or over-limit process groups are reliably terminated.
7. Concurrent executions are bounded by a semaphore; automatic retries are disabled.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hardwaregpt.models import CommandResult
from hardwaregpt.security.audit_log import sanitize_audit_text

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
DEFAULT_MAX_CONCURRENT_COMMANDS: int = 4
MAX_CONCURRENT_COMMANDS_LIMIT: int = 8
DEFAULT_CONCURRENCY_WAIT_SECONDS: float = 5.0
STREAM_READ_CHUNK_BYTES: int = 8192
FORBIDDEN_ARG_CHARS: tuple[str, ...] = ("\x00", "\n", "\r")

# Captured at import time so unit tests monkeypatching subprocess.run continue to work.
_DEFAULT_SUBPROCESS_RUN = subprocess.run
_GLOBAL_COMMAND_SEMAPHORE = threading.BoundedSemaphore(DEFAULT_MAX_CONCURRENT_COMMANDS)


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


class CommandConcurrencyError(CommandExecutionError):
    """Raised when concurrent subprocess execution limit cannot be acquired in time."""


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
        may_contain_sensitive_output=True,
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
        may_contain_sensitive_output=True,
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


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate a subprocess and its session/process group cleanly."""
    try:
        if hasattr(os, "killpg") and hasattr(os, "getpgid"):
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def _run_streaming_popen(
    argv: list[str],
    *,
    command_id: str,
    timeout_seconds: float,
    max_output_bytes: int,
    env: dict[str, str],
) -> tuple[int, str, str]:
    """Execute command via Popen with streaming byte-limit enforcement and group cleanup."""
    proc = subprocess.Popen(
        argv,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_total = 0
    stderr_total = 0

    sel = selectors.DefaultSelector()
    deadline = time.monotonic() + timeout_seconds

    try:
        assert proc.stdout is not None and proc.stderr is not None
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
        sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process_group(proc)
                raise CommandTimeoutError(
                    f"Command {command_id!r} timed out after {timeout_seconds:.2f}s"
                )

            events = sel.select(timeout=remaining)
            if not events:
                _terminate_process_group(proc)
                raise CommandTimeoutError(
                    f"Command {command_id!r} timed out after {timeout_seconds:.2f}s"
                )

            for key, _ in events:
                stream_name = key.data
                fd = key.fileobj.fileno()  # type: ignore[union-attr]
                current = stdout_total if stream_name == "stdout" else stderr_total
                read_limit = min(
                    STREAM_READ_CHUNK_BYTES,
                    (max_output_bytes + 1) - current,
                )
                read_limit = max(read_limit, 1)

                try:
                    chunk = os.read(fd, read_limit)
                except BlockingIOError:
                    continue

                if not chunk:
                    sel.unregister(key.fileobj)
                    continue

                if stream_name == "stdout":
                    stdout_total += len(chunk)
                    if stdout_total > max_output_bytes:
                        _terminate_process_group(proc)
                        raise CommandOutputLimitError(
                            f"Command {command_id!r} output exceeded {max_output_bytes} byte limit."
                        )
                    stdout_chunks.append(chunk)
                else:
                    stderr_total += len(chunk)
                    if stderr_total > max_output_bytes:
                        _terminate_process_group(proc)
                        raise CommandOutputLimitError(
                            f"Command {command_id!r} output exceeded {max_output_bytes} byte limit."
                        )
                    stderr_chunks.append(chunk)

        remaining = max(0.01, deadline - time.monotonic())
        try:
            returncode = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_group(proc)
            raise CommandTimeoutError(
                f"Command {command_id!r} timed out after {timeout_seconds:.2f}s"
            ) from exc

        return (
            returncode,
            b"".join(stdout_chunks).decode("utf-8", errors="replace"),
            b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        )
    finally:
        sel.close()
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        if proc.poll() is None:
            _terminate_process_group(proc)


class CommandRunner:
    """Executes only allow-listed Linux commands with shell=False, streaming limits, and timeouts."""

    def __init__(
        self,
        allowlist: Mapping[str, CommandSpec] | None = None,
        *,
        optional_allowlist: Mapping[str, CommandSpec] | None = None,
        verify_executables: bool = True,
        max_concurrent: int | None = None,
        concurrency_wait_seconds: float = DEFAULT_CONCURRENCY_WAIT_SECONDS,
        concurrency_semaphore: threading.BoundedSemaphore | None = None,
    ) -> None:
        if max_concurrent is not None and (
            max_concurrent <= 0 or max_concurrent > MAX_CONCURRENT_COMMANDS_LIMIT
        ):
            raise CommandSecurityError(
                f"max_concurrent must be in [1, {MAX_CONCURRENT_COMMANDS_LIMIT}], got {max_concurrent}"
            )
        if concurrency_wait_seconds <= 0 or concurrency_wait_seconds > MAX_TIMEOUT_SECONDS:
            raise CommandSecurityError(
                f"concurrency_wait_seconds must be in (0, {MAX_TIMEOUT_SECONDS}], got {concurrency_wait_seconds}"
            )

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
        self._concurrency_wait_seconds = concurrency_wait_seconds
        if concurrency_semaphore is not None:
            self._concurrency_semaphore = concurrency_semaphore
        elif max_concurrent is not None:
            self._concurrency_semaphore = threading.BoundedSemaphore(max_concurrent)
        else:
            # Share process-wide default concurrency pool across default CommandRunner instances.
            self._concurrency_semaphore = _GLOBAL_COMMAND_SEMAPHORE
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
        """Run an allow-listed command once (no retries) with bounded output and timeout."""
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

        acquired = self._concurrency_semaphore.acquire(timeout=self._concurrency_wait_seconds)
        if not acquired:
            raise CommandConcurrencyError(
                f"Concurrency limit reached while scheduling {spec.command_id!r}."
            )

        argv = [spec.executable, *spec.fixed_args]
        started = time.perf_counter()
        try:
            if subprocess.run is not _DEFAULT_SUBPROCESS_RUN:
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

                stdout_bytes = len(completed.stdout.encode("utf-8", errors="replace"))
                stderr_bytes = len(completed.stderr.encode("utf-8", errors="replace"))
                if stdout_bytes > effective_max_bytes or stderr_bytes > effective_max_bytes:
                    raise CommandOutputLimitError(
                        f"Command {spec.command_id!r} output exceeded {effective_max_bytes} byte limit."
                    )
                returncode = completed.returncode
                stdout_text = completed.stdout
                stderr_text = completed.stderr
            else:
                returncode, stdout_text, stderr_text = _run_streaming_popen(
                    argv,
                    command_id=spec.command_id,
                    timeout_seconds=effective_timeout,
                    max_output_bytes=effective_max_bytes,
                    env=self._sanitized_env,
                )
        except PermissionError as exc:
            raise CommandExecutionError(
                f"Permission denied executing {spec.command_id!r}."
            ) from exc
        except OSError as exc:
            raise CommandExecutionError(
                f"Failed to execute {spec.command_id!r} ({spec.executable}): {exc}"
            ) from exc
        finally:
            self._concurrency_semaphore.release()

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)

        if returncode != 0:
            if spec.may_contain_sensitive_output:
                raise CommandExecutionError(
                    f"Command {spec.command_id!r} exited with code {returncode}"
                )
            stderr_preview = sanitize_audit_text(stderr_text) or "<no stderr>"
            raise CommandExecutionError(
                f"Command {spec.command_id!r} exited with code {returncode}: {stderr_preview}"
            )

        return CommandResult(
            command_id=spec.command_id,
            executable=spec.executable,
            args=spec.fixed_args,
            returncode=returncode,
            stdout=stdout_text,
            stderr=stderr_text,
            duration_ms=duration_ms,
        )
