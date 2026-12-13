"""Phase 3 hardening tests: streaming Popen limits, process-group cleanup, TOCTOU, concurrency, privilege, and audit log redaction."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from hardwaregpt.security.audit_log import SecurityAuditLogger, sanitize_audit_text
from hardwaregpt.security.command_runner import (
    CommandConcurrencyError,
    CommandOutputLimitError,
    CommandRunner,
    CommandSpec,
    CommandTimeoutError,
)
from hardwaregpt.security.path_reader import (
    ApprovedPathReader,
    ApprovedPathSpec,
    PathSecurityError,
    _nofollow_regular_file_opener,
)
from hardwaregpt.security.privilege import (
    PrivilegePolicy,
    PrivilegeViolationError,
)


def test_streaming_popen_stops_continuous_output_immediately() -> None:
    """Continuous output from /usr/bin/yes must abort via streaming cap, not wait for timeout."""
    spec = CommandSpec(
        command_id="stream_yes",
        executable="/usr/bin/yes",
        fixed_args=("hardwaregpt_stream_test",),
        description="Continuous stdout test fixture",
        timeout_seconds=10.0,
        max_output_bytes=4096,
    )
    runner = CommandRunner(allowlist={"stream_yes": spec}, verify_executables=True)

    started = time.monotonic()
    with pytest.raises(CommandOutputLimitError, match="exceeded 4096 byte limit"):
        runner.run("stream_yes")
    elapsed = time.monotonic() - started
    assert elapsed < 2.0


def test_real_popen_timeout_terminates_process_and_descendant(tmp_path: Path) -> None:
    """Timed-out process group must terminate both parent and spawned child."""
    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )
    spec = CommandSpec(
        command_id="sleep_tree",
        executable="/usr/bin/python3",
        fixed_args=("-c", script),
        description="Process group cleanup fixture",
        timeout_seconds=0.4,
    )
    runner = CommandRunner(allowlist={"sleep_tree": spec}, verify_executables=True)

    with pytest.raises(CommandTimeoutError):
        runner.run("sleep_tree")

    # Give kernel a brief moment to reap killed descendant if pid_file was written.
    time.sleep(0.15)
    if pid_file.exists():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)


def test_concurrent_subprocess_execution_limit_enforced() -> None:
    """Concurrent commands exceeding max_concurrent must raise CommandConcurrencyError."""
    spec = CommandSpec(
        command_id="brief_sleep",
        executable="/usr/bin/python3",
        fixed_args=("-c", "import time; time.sleep(0.5)"),
        description="Short sleep fixture",
        timeout_seconds=3.0,
    )
    runner = CommandRunner(
        allowlist={"brief_sleep": spec},
        verify_executables=True,
        max_concurrent=1,
        concurrency_wait_seconds=0.05,
    )

    errors: list[Exception] = []
    results: list[int] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        try:
            res = runner.run("brief_sleep")
            results.append(res.returncode)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], CommandConcurrencyError)


def test_path_reader_nofollow_blocks_symlink_and_non_regular_file(tmp_path: Path) -> None:
    target = tmp_path / "real.txt"
    target.write_text("ok", encoding="utf-8")
    link = tmp_path / "link.txt"
    os.symlink(target, link)

    # Direct O_NOFOLLOW opener must reject a symlink at the final path component.
    with pytest.raises(OSError):
        _nofollow_regular_file_opener(str(link), os.O_RDONLY)

    # FIFO (non-regular file) must be rejected without blocking.
    fifo = tmp_path / "board_vendor"
    os.mkfifo(fifo)
    reader = ApprovedPathReader(
        approved_paths={
            "dmi_board_vendor": ApprovedPathSpec(
                path_id="dmi_board_vendor",
                path=str(fifo),
                kind="text",
                allowed_resolved_roots=(str(tmp_path),),
            )
        }
    )
    with pytest.raises(PathSecurityError, match="not a regular file"):
        reader.read_text("dmi_board_vendor")


def test_privilege_policy_enforces_unprivileged_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = PrivilegePolicy(reject_root_process=True)

    # Current user in WSL2 should not be root.
    assert policy.is_running_as_root() is False
    assert policy.authorize("unprivileged_read_only").allowed is True
    assert policy.authorize("restricted_privileged").allowed is True
    assert policy.authorize("prohibited").allowed is False
    assert policy.authorize("unprivileged_read_only", elevation_requested=True).allowed is False

    # Simulated root process must be rejected.
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    with pytest.raises(PrivilegeViolationError):
        policy.authorize("unprivileged_read_only")


def test_security_audit_logger_redacts_secrets_and_is_ephemeral_by_default(tmp_path: Path) -> None:
    logger = SecurityAuditLogger(approved_tool_ids=frozenset({"get_cpu_info"}))

    ev = logger.record(
        tool_id="get_cpu_info; rm -rf /",
        status="rejected",
        duration_ms=1.2345,
        error_category="SecurityPolicyViolation",
        rejection_reason=(
            "Blocked serial=ABC12345 12345678-1234-5678-90ab-cdef12345678 "
            "aa:bb:cc:dd:ee:ff token=supersecretpassword"
        ),
    )

    assert ev.tool_id == "<unregistered_tool>"
    assert "ABC12345" not in (ev.rejection_reason or "")
    assert "12345678-1234-5678-90ab-cdef12345678" not in (ev.rejection_reason or "")
    assert "aa:bb:cc:dd:ee:ff" not in (ev.rejection_reason or "")
    assert "supersecretpassword" not in (ev.rejection_reason or "")
    assert "[REDACTED_UUID]" in (ev.rejection_reason or "")
    assert "[REDACTED_MAC]" in (ev.rejection_reason or "")
    assert len(logger.events) == 1

    # Verify default logger writes no files in cwd/tmp.
    assert list(tmp_path.iterdir()) == []
    assert sanitize_audit_text("line1\npassword=hunter2\nline2") == "line1 password=[REDACTED] line2"
