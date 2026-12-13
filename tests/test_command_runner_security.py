"""Security and validation tests for the allow-listed CommandRunner."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from hardwaregpt.security.command_runner import (
    ALLOWED_COMMANDS,
    CommandExecutionError,
    CommandRunner,
    CommandSecurityError,
    CommandSpec,
    CommandTimeoutError,
    validate_command_spec,
)


def test_default_allowlist_specs_are_valid_and_present_in_wsl() -> None:
    runner = CommandRunner()
    assert set(runner.allowed_command_ids) == set(ALLOWED_COMMANDS.keys())
    for command_id in runner.allowed_command_ids:
        spec = runner.get_spec(command_id)
        validate_command_spec(spec, check_filesystem=True)
        assert spec.executable.startswith(("/usr/bin/", "/bin/"))
        assert isinstance(spec.fixed_args, tuple)


@pytest.mark.parametrize(
    "bad_command_id",
    [
        "",
        "bash",
        "sh",
        "rm -rf /",
        "uname_all; id",
        "uname_all && whoami",
        "lscpu_json | cat",
        "../usr/bin/lscpu",
        "/usr/bin/uname",
    ],
)
def test_unknown_or_injection_command_id_is_rejected(bad_command_id: str) -> None:
    runner = CommandRunner()
    with pytest.raises(CommandSecurityError):
        runner.run(bad_command_id)


@pytest.mark.parametrize(
    "bad_executable",
    [
        "uname",
        "./uname",
        "usr/bin/uname",
        "/tmp/uname",
        "/home/dell/evil",
        "/usr/local/bin/custom",
        "/usr/bin/../tmp/evil",
        "/usr/bin/uname\x00",
        "/usr/bin/uname\n",
    ],
)
def test_untrusted_or_non_absolute_executable_is_rejected(bad_executable: str) -> None:
    spec = CommandSpec(
        command_id="bad_exe",
        executable=bad_executable,
        fixed_args=("-a",),
        description="Invalid executable test",
    )
    with pytest.raises(CommandSecurityError):
        validate_command_spec(spec, check_filesystem=False)


def test_forbidden_control_chars_in_fixed_args_rejected() -> None:
    spec = CommandSpec(
        command_id="bad_arg",
        executable="/usr/bin/uname",
        fixed_args=("-a\nrm -rf /",),
        description="Bad argument test",
    )
    with pytest.raises(CommandSecurityError):
        validate_command_spec(spec, check_filesystem=False)


@pytest.mark.parametrize("bad_timeout", [0.0, -1.0, 31.0, 120.0])
def test_out_of_bounds_timeout_is_rejected(bad_timeout: float) -> None:
    runner = CommandRunner()
    with pytest.raises(CommandSecurityError):
        runner.run("uname_all", timeout_seconds=bad_timeout)


def test_mismatched_allowlist_key_rejected() -> None:
    spec = CommandSpec(
        command_id="uname_all",
        executable="/usr/bin/uname",
        fixed_args=("-a",),
        description="Mismatched key test",
    )
    with pytest.raises(CommandSecurityError):
        CommandRunner(allowlist={"wrong_key": spec}, verify_executables=False)


def test_runner_invokes_subprocess_with_shell_false_and_sanitized_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[dict[str, object]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        recorded_calls.append({"argv": argv, "kwargs": kwargs})
        return SimpleNamespace(returncode=0, stdout="Linux ARK 6.18 x86_64 GNU/Linux\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    runner = CommandRunner(verify_executables=True)
    result = runner.run("uname_all", timeout_seconds=2.5)

    assert result.returncode == 0
    assert len(recorded_calls) == 1
    call = recorded_calls[0]
    assert call["argv"] == ["/usr/bin/uname", "-a"]
    kwargs = call["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 2.5
    assert kwargs["env"] == {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C"}


def test_runner_raises_command_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd=["/usr/bin/uname", "-a"], timeout=0.1)

    monkeypatch.setattr(subprocess, "run", fake_timeout)

    runner = CommandRunner(verify_executables=True)
    with pytest.raises(CommandTimeoutError, match="timed out"):
        runner.run("uname_all", timeout_seconds=0.1)


def test_runner_raises_command_execution_error_on_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fail(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=2, stdout="", stderr="simulated failure")

    monkeypatch.setattr(subprocess, "run", fake_fail)

    runner = CommandRunner(verify_executables=True)
    with pytest.raises(CommandExecutionError, match="exited with code 2"):
        runner.run("uname_all")
