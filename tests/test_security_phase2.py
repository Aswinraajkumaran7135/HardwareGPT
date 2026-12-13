"""Phase 2 security tests for CommandRunner and ApprovedPathReader."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hardwaregpt.security.command_runner import (
    EXPLICITLY_APPROVED_EXECUTABLES,
    OPTIONAL_COMMANDS,
    CommandExecutionError,
    CommandOutputLimitError,
    CommandRunner,
    CommandSecurityError,
    CommandSpec,
    CommandUnavailableError,
    validate_command_spec,
)
from hardwaregpt.security.path_reader import (
    APPROVED_HARDWARE_PATHS,
    FORBIDDEN_PATH_TOKENS,
    ApprovedPathReader,
    ApprovedPathSpec,
    PathSecurityError,
    validate_approved_path_spec,
)


def test_explicit_sbin_and_wsl_executables_narrowly_scoped() -> None:
    assert "/usr/sbin/dmidecode" in EXPLICITLY_APPROVED_EXECUTABLES
    assert "/usr/lib/wsl/lib/nvidia-smi" in EXPLICITLY_APPROVED_EXECUTABLES

    for bad_exe in (
        "/usr/sbin/useradd",
        "/usr/sbin/reboot",
        "/usr/sbin/visudo",
        "/usr/lib/wsl/lib/libdxcore.so",
    ):
        spec = CommandSpec(
            command_id="bad_explicit",
            executable=bad_exe,
            fixed_args=(),
            description="Should fail",
        )
        with pytest.raises(CommandSecurityError):
            validate_command_spec(spec, check_filesystem=False)


def test_optional_nvidia_smi_specs_exclude_identifying_fields() -> None:
    for cmd_id in ("nvidia_smi_bin", "nvidia_smi_wsl"):
        spec = OPTIONAL_COMMANDS[cmd_id]
        args_joined = " ".join(spec.fixed_args).lower()
        assert "serial" not in args_joined
        assert "uuid" not in args_joined
        validate_command_spec(spec, check_filesystem=False)


def test_output_size_limit_enforced_without_leaking_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_payload = "SERIAL-LEAK-12345 " * 200

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout=secret_payload, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner = CommandRunner(verify_executables=True)

    with pytest.raises(CommandOutputLimitError) as exc_info:
        runner.run("lshw_json", max_output_bytes=128)
    assert "SERIAL-LEAK" not in str(exc_info.value)


def test_sensitive_command_nonzero_exit_does_not_leak_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fail(argv: list[str], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="sensitive-serial-XYZ-999 permission error",
        )

    monkeypatch.setattr(subprocess, "run", fake_fail)
    runner = CommandRunner(verify_executables=True)

    with pytest.raises(CommandExecutionError) as exc_info:
        runner.run("lshw_json")
    assert "sensitive-serial" not in str(exc_info.value)


def test_missing_optional_command_raises_command_unavailable(tmp_path: Path) -> None:
    missing_spec = CommandSpec(
        command_id="missing_opt",
        executable="/usr/bin/definitely_nonexistent_hw_tool_xyz",
        fixed_args=(),
        description="Missing optional test",
        optional=True,
    )
    runner = CommandRunner(
        allowlist={},
        optional_allowlist={"missing_opt": missing_spec},
        verify_executables=True,
    )
    assert runner.is_available("missing_opt") is False
    with pytest.raises(CommandUnavailableError):
        runner.run("missing_opt")


def test_permission_error_executing_command_raises_execution_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_perm(*args: object, **kwargs: object) -> None:
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(subprocess, "run", fake_perm)
    runner = CommandRunner(verify_executables=True)
    with pytest.raises(CommandExecutionError, match="Permission denied"):
        runner.run("uname_all")


def test_approved_hardware_paths_exclude_sensitive_tokens() -> None:
    reader = ApprovedPathReader()
    for path_id in reader.approved_path_ids:
        spec = reader.get_spec(path_id)
        validate_approved_path_spec(spec)
        lowered = spec.path.lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            assert tok not in lowered


@pytest.mark.parametrize(
    "bad_path_id",
    [
        "",
        "/etc/passwd",
        "/sys/class/dmi/id/product_serial",
        "dmi_product_serial",
        "dmi_product_uuid",
        "../etc/shadow",
    ],
)
def test_unapproved_path_id_rejected(bad_path_id: str) -> None:
    reader = ApprovedPathReader()
    with pytest.raises(PathSecurityError):
        reader.read_text(bad_path_id)


@pytest.mark.parametrize(
    "bad_path",
    [
        "relative/path",
        "/sys/class/dmi/id/product_serial",
        "/sys/class/dmi/id/product_uuid",
        "/sys/class/dmi/id/chassis_asset_tag",
        "/sys/class/dmi/id/../board_vendor",
        "/sys/class/dmi/id/board_vendor\x00",
    ],
)
def test_forbidden_approved_path_spec_rejected(bad_path: str) -> None:
    spec = ApprovedPathSpec(
        path_id="bad_spec",
        path=bad_path,
        kind="text",
        allowed_resolved_roots=("/sys/devices/virtual/dmi/id",),
    )
    with pytest.raises(PathSecurityError):
        validate_approved_path_spec(spec)


def test_approved_path_reader_handles_legitimate_sysfs_symlink_and_blocks_escape(
    tmp_path: Path,
) -> None:
    real_dmi_dir = tmp_path / "sys" / "devices" / "virtual" / "dmi" / "id"
    class_dmi_dir = tmp_path / "sys" / "class" / "dmi"
    real_dmi_dir.mkdir(parents=True)
    class_dmi_dir.mkdir(parents=True)

    board_file = real_dmi_dir / "board_vendor"
    board_file.write_text("LENOVO\n", encoding="utf-8")

    # Symlink /sys/class/dmi/id -> ../../devices/virtual/dmi/id
    os.symlink(real_dmi_dir, class_dmi_dir / "id")

    secret_file = tmp_path / "etc_secret"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    escape_link = real_dmi_dir / "bios_vendor"
    os.symlink(secret_file, escape_link)

    oversized_file = real_dmi_dir / "board_name"
    oversized_file.write_text("X" * 200, encoding="utf-8")

    reader = ApprovedPathReader(
        approved_paths={
            "dmi_board_vendor": ApprovedPathSpec(
                path_id="dmi_board_vendor",
                path=str(class_dmi_dir / "id" / "board_vendor"),
                kind="text",
                allowed_resolved_roots=(str(real_dmi_dir), str(class_dmi_dir / "id")),
            ),
            "dmi_bios_vendor": ApprovedPathSpec(
                path_id="dmi_bios_vendor",
                path=str(class_dmi_dir / "id" / "bios_vendor"),
                kind="text",
                allowed_resolved_roots=(str(real_dmi_dir), str(class_dmi_dir / "id")),
            ),
            "dmi_board_name": ApprovedPathSpec(
                path_id="dmi_board_name",
                path=str(class_dmi_dir / "id" / "board_name"),
                kind="text",
                allowed_resolved_roots=(str(real_dmi_dir), str(class_dmi_dir / "id")),
                max_bytes=64,
            ),
            "dmi_missing": ApprovedPathSpec(
                path_id="dmi_missing",
                path=str(class_dmi_dir / "id" / "board_version"),
                kind="text",
                allowed_resolved_roots=(str(real_dmi_dir), str(class_dmi_dir / "id")),
            ),
        }
    )

    ok_res = reader.read_text("dmi_board_vendor")
    assert ok_res.status == "available"
    assert ok_res.value == "LENOVO"

    missing_res = reader.read_text("dmi_missing")
    assert missing_res.status == "missing"
    assert missing_res.value is None

    oversized_res = reader.read_text("dmi_board_name")
    assert oversized_res.status == "error"
    assert "exceeded" in (oversized_res.error_reason or "")

    with pytest.raises(PathSecurityError):
        reader.read_text("dmi_bios_vendor")


def test_approved_path_reader_handles_permission_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dmi_dir = tmp_path / "dmi"
    dmi_dir.mkdir()
    vendor = dmi_dir / "board_vendor"
    vendor.write_text("ASUSTeK", encoding="utf-8")

    reader = ApprovedPathReader(
        approved_paths={
            "dmi_board_vendor": ApprovedPathSpec(
                path_id="dmi_board_vendor",
                path=str(vendor),
                kind="text",
                allowed_resolved_roots=(str(dmi_dir),),
            )
        }
    )

    def deny_open(*args: object, **kwargs: object) -> object:
        raise PermissionError("Permission denied")

    monkeypatch.setattr("builtins.open", deny_open)
    res = reader.read_text("dmi_board_vendor")
    assert res.status == "permission_denied"
    assert res.value is None


def test_dev_dxg_presence_check_never_opens_device(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = ApprovedPathReader()

    def forbid_open(*args: object, **kwargs: object) -> object:
        raise AssertionError("open() must never be called on /dev/dxg")

    monkeypatch.setattr("builtins.open", forbid_open)
    res = reader.check_device_presence("wsl_dxg_device")
    assert res.path_id == "wsl_dxg_device"
    assert res.status in ("available", "missing")
    with pytest.raises(PathSecurityError):
        reader.read_text("wsl_dxg_device")
