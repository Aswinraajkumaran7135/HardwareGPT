"""Regression tests for Phase 3 security acceptance review findings."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from hardwaregpt.cli import main as cli_main
from hardwaregpt.models import CommandResult
from hardwaregpt.security.command_runner import CommandRunner, CommandSpec
from hardwaregpt.security.path_reader import _nofollow_regular_file_opener
from hardwaregpt.tools.dispatcher import ToolDispatcher
from hardwaregpt.tools.registry import TOOL_REGISTRY, ToolDefinition


def test_dispatcher_enforces_tool_level_timeout_across_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_timeouts: list[float | None] = []

    class _SlowRunner:
        def is_available(self, _cid: str) -> bool:
            return True

        def run(self, cid: str, *, timeout_seconds: float | None = None, **_kwargs: object) -> CommandResult:
            observed_timeouts.append(timeout_seconds)
            time.sleep(0.08)
            if cid == "uname_all":
                out = "Linux host 6.8 x86_64 GNU/Linux"
            elif cid == "proc_version":
                out = "Linux version 6.8"
            else:
                out = json.dumps({"lscpu": [{"field": "Architecture:", "data": "x86_64"}]})
            return CommandResult(
                command_id=cid,
                executable="/usr/bin/uname",
                args=(),
                returncode=0,
                stdout=out,
                stderr="",
                duration_ms=80.0,
            )

    tight_def = ToolDefinition(
        tool_id="get_environment_info",
        description=TOOL_REGISTRY["get_environment_info"].description,
        input_model=TOOL_REGISTRY["get_environment_info"].input_model,
        output_model=TOOL_REGISTRY["get_environment_info"].output_model,
        required_permission="unprivileged_read_only",
        timeout_seconds=0.12,  # Less than 3 x 0.08s = 0.24s total.
        required_commands=TOOL_REGISTRY["get_environment_info"].required_commands,
    )
    patched_registry = MappingProxyType({**TOOL_REGISTRY, "get_environment_info": tight_def})
    monkeypatch.setattr("hardwaregpt.tools.dispatcher.TOOL_REGISTRY", patched_registry)

    dispatcher = ToolDispatcher(runner=_SlowRunner())  # type: ignore[arg-type]
    resp = dispatcher.dispatch("get_environment_info", {})

    assert resp.ok is False
    assert resp.status == "error"
    assert resp.error is not None
    assert resp.error.code == "CommandTimeoutError"
    assert observed_timeouts and all(t is not None and t <= 0.12 for t in observed_timeouts)


def test_concurrency_semaphores_shared_across_default_instances() -> None:
    r1 = CommandRunner(verify_executables=False)
    r2 = CommandRunner(verify_executables=False)
    assert r1._concurrency_semaphore is r2._concurrency_semaphore

    d1 = ToolDispatcher(runner=r1)
    d2 = ToolDispatcher(runner=r2)
    assert d1._concurrency_semaphore is d2._concurrency_semaphore

    # Verify concurrent dispatches across two ToolDispatcher instances share a semaphore.
    shared_sem = threading.BoundedSemaphore(1)

    class _SlowEnvRunner:
        def is_available(self, _cid: str) -> bool:
            return True

        def run(self, cid: str, **_kwargs: object) -> CommandResult:
            time.sleep(0.25)
            if cid == "uname_all":
                out = "Linux host 6.8 x86_64 GNU/Linux"
            elif cid == "proc_version":
                out = "Linux version 6.8"
            else:
                out = json.dumps({"lscpu": [{"field": "Architecture:", "data": "x86_64"}]})
            return CommandResult(
                command_id=cid,
                executable="/usr/bin/uname",
                args=(),
                returncode=0,
                stdout=out,
                stderr="",
                duration_ms=250.0,
            )

    disp_a = ToolDispatcher(
        runner=_SlowEnvRunner(),  # type: ignore[arg-type]
        concurrency_semaphore=shared_sem,
        concurrency_wait_seconds=0.05,
    )
    disp_b = ToolDispatcher(
        runner=_SlowEnvRunner(),  # type: ignore[arg-type]
        concurrency_semaphore=shared_sem,
        concurrency_wait_seconds=0.05,
    )

    outcomes: list[str] = []
    barrier = threading.Barrier(2)

    def invoke(d: ToolDispatcher) -> None:
        barrier.wait()
        outcomes.append(d.dispatch("get_environment_info", {}).status)

    t1 = threading.Thread(target=invoke, args=(disp_a,))
    t2 = threading.Thread(target=invoke, args=(disp_b,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert sorted(outcomes) == ["error", "success"]


def test_path_opener_rejects_intermediate_parent_directory_symlink(tmp_path: Path) -> None:
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    target_file = real_dir / "board_vendor"
    target_file.write_text("LENOVO", encoding="utf-8")

    symlink_parent = tmp_path / "sym_parent"
    os.symlink(real_dir, symlink_parent)

    # Even though board_vendor itself is a regular file, the intermediate dir is a symlink.
    with pytest.raises(OSError):
        _nofollow_regular_file_opener(str(symlink_parent / "board_vendor"), os.O_RDONLY)


def test_cli_entrypoints_cannot_bypass_least_privilege_as_root(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    monkeypatch.setattr("os.geteuid", lambda: 0)

    for argv in (["--section", "env"], ["--json"], ["--list-tools"]):
        rc = cli_main(argv)
        captured = capsys.readouterr()
        assert rc == 1
        assert "Security policy violation" in captured.err


@pytest.mark.parametrize(
    "override_args",
    [
        {"persist_path": "/tmp/attacker_audit.log"},
        {"log_file": "/tmp/attacker_audit.log"},
        {"log_path": "/tmp/attacker_audit.log"},
        {"audit_log": "/tmp/attacker_audit.log"},
        {"max_output_bytes": 100_000_000},
        {"max_concurrent": 999},
        {"verify_executables": False},
        {"reject_root_process": False},
    ],
)
def test_untrusted_requests_cannot_override_logging_or_security_settings(
    override_args: dict[str, object],
    tmp_path: Path,
) -> None:
    dispatcher = ToolDispatcher()
    resp = dispatcher.dispatch("get_cpu_info", override_args)

    assert resp.ok is False
    assert resp.status == "rejected"
    assert resp.error is not None
    assert resp.error.code == "SecurityPolicyViolation"
    assert not (tmp_path / "attacker_audit.log").exists()


def test_no_sensitive_leakage_in_runner_errors_or_validation_rejections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fail(argv: list[str], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr=(
                "error serial=TOPSECRET999 "
                "12345678-1234-5678-90ab-cdef12345678 "
                "aa:bb:cc:dd:ee:ff token=secretval"
            ),
        )

    monkeypatch.setattr(subprocess, "run", fake_fail)
    runner = CommandRunner(verify_executables=True)

    with pytest.raises(Exception) as exc_info:
        runner.run("uname_all")
    err_msg = str(exc_info.value)
    for secret in (
        "TOPSECRET999",
        "12345678-1234-5678-90ab-cdef12345678",
        "aa:bb:cc:dd:ee:ff",
        "secretval",
    ):
        assert secret not in err_msg

    # Also verify ValidationError / untrusted input secrets do not echo in dispatcher responses or logs.
    dispatcher = ToolDispatcher()
    resp = dispatcher.dispatch_json(
        json.dumps(
            {
                "tool_id": "get_cpu_info",
                "arguments": {"bad_field": "SECRET-INPUT-VALUE-777"},
            }
        )
    )
    assert resp.ok is False
    assert "SECRET-INPUT-VALUE-777" not in resp.model_dump_json()
    assert "SECRET-INPUT-VALUE-777" not in dispatcher.audit_logger.events[-1].model_dump_json()
