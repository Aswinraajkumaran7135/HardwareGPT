"""Runtime environment and virtualization boundary inspector."""

from __future__ import annotations

import json
import platform

from hardwaregpt.models import EnvironmentInfo, HardwareScope
from hardwaregpt.security.command_runner import CommandRunner


def _parse_lscpu_fields(raw_json: str) -> dict[str, str]:
    payload = json.loads(raw_json)
    entries = payload.get("lscpu", [])
    fields: dict[str, str] = {}
    for entry in entries:
        key = str(entry.get("field", "")).rstrip(":").strip()
        value = str(entry.get("data", "")).strip()
        if key:
            fields[key] = value
    return fields


def parse_uname_output(uname_stdout: str) -> tuple[str, str, str]:
    """Extract (hostname, kernel_release, architecture) from `uname -a` output."""
    tokens = uname_stdout.strip().split()
    if len(tokens) < 5:
        uname_info = platform.uname()
        return uname_info.node, uname_info.release, uname_info.machine

    hostname = tokens[1]
    kernel_release = tokens[2]
    if tokens[-1] == "GNU/Linux" and len(tokens) >= 6:
        architecture = tokens[-2]
    elif tokens[-1] == "Linux" and len(tokens) >= 5:
        architecture = tokens[-2]
    else:
        architecture = platform.machine() or "unknown"
    return hostname, kernel_release, architecture


def inspect_environment(runner: CommandRunner | None = None) -> EnvironmentInfo:
    """Inspect OS kernel, WSL2 status, and hypervisor virtualization boundary."""
    active_runner = runner or CommandRunner()
    uname_res = active_runner.run("uname_all")
    proc_ver_res = active_runner.run("proc_version")
    lscpu_res = active_runner.run("lscpu_json")

    hostname, kernel_release, architecture = parse_uname_output(uname_res.stdout)
    kernel_version = proc_ver_res.stdout.strip() or uname_res.stdout.strip()
    lscpu_fields = _parse_lscpu_fields(lscpu_res.stdout)

    hypervisor_vendor = lscpu_fields.get("Hypervisor vendor") or None
    virtualization_type = lscpu_fields.get("Virtualization type") or None

    lower_rel = kernel_release.lower()
    lower_ver = kernel_version.lower()
    is_wsl = (
        "microsoft" in lower_rel
        or "wsl" in lower_rel
        or "microsoft" in lower_ver
        or "wsl" in lower_ver
    )

    if is_wsl:
        wsl_version: str | None = (
            "WSL2" if ("wsl2" in lower_rel or "wsl2" in lower_ver) else "WSL1"
        )
        scope: HardwareScope = "wsl_virtual_guest"
        scope_note = (
            f"Running inside {wsl_version} virtualized Linux guest "
            f"(hypervisor: {hypervisor_vendor or 'Microsoft'}). "
            "Metrics reflect the WSL2 VM environment, not direct bare-metal physical laptop hardware."
        )
    elif hypervisor_vendor:
        wsl_version = None
        scope = "virtual_machine"
        scope_note = (
            f"Running inside a non-WSL virtual machine (hypervisor: {hypervisor_vendor}, "
            f"type: {virtualization_type or 'unknown'}). Metrics reflect VM-allocated resources."
        )
    else:
        wsl_version = None
        scope = "native_linux_host"
        scope_note = (
            "Running on non-WSL Linux without a hypervisor reported by lscpu. "
            "Bare-metal hardware is not assumed without corroborating DMI/PCIe evidence "
            "(containerized or nested environments may hide hypervisor flags)."
        )

    return EnvironmentInfo(
        hostname=hostname,
        kernel_release=kernel_release,
        kernel_version=kernel_version,
        architecture=architecture,
        is_wsl=is_wsl,
        wsl_version=wsl_version,
        hypervisor_vendor=hypervisor_vendor,
        virtualization_type=virtualization_type,
        scope=scope,
        scope_note=scope_note,
    )
