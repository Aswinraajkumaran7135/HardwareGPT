"""CPU topology and capability inspector."""

from __future__ import annotations

import json

from hardwaregpt.models import CpuInfo, EnvironmentInfo
from hardwaregpt.security.command_runner import CommandRunner


def _optional_int(raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_lscpu_json(
    raw_json: str,
    *,
    environment: EnvironmentInfo | None = None,
) -> CpuInfo:
    """Parse `lscpu -J` JSON output into a validated CpuInfo model."""
    payload = json.loads(raw_json)
    entries = payload.get("lscpu", [])
    fields: dict[str, str] = {}
    for entry in entries:
        key = str(entry.get("field", "")).rstrip(":").strip()
        value = str(entry.get("data", "")).strip()
        if key:
            fields[key] = value

    hypervisor_vendor = fields.get("Hypervisor vendor") or None
    virtualization_type = fields.get("Virtualization type") or None
    is_wsl = environment.is_wsl if environment is not None else (
        hypervisor_vendor is not None and "microsoft" in hypervisor_vendor.lower()
    )

    if environment is not None:
        scope = environment.scope
    elif is_wsl:
        scope = "wsl_virtual_guest"
    elif hypervisor_vendor:
        scope = "unknown"
    else:
        scope = "native_linux_host"

    logical_cpus = _optional_int(fields.get("CPU(s)")) or 0
    notes: list[str] = []
    if scope == "wsl_virtual_guest":
        notes.append(
            "CPU model and instruction flags reflect host CPU pass-through via Hyper-V/WSL2."
        )
        notes.append(
            f"Logical CPU count ({logical_cpus}) reflects vCPUs allocated to the WSL2 VM, "
            "and direct bare-metal sensors (thermals, package power, fan RPM, MSRs) are not exposed."
        )

    return CpuInfo(
        architecture=fields.get("Architecture", "unknown"),
        model_name=fields.get("Model name", "unknown"),
        vendor_id=fields.get("Vendor ID") or None,
        logical_cpus=logical_cpus,
        cores_per_socket=_optional_int(fields.get("Core(s) per socket")),
        threads_per_core=_optional_int(fields.get("Thread(s) per core")),
        sockets=_optional_int(fields.get("Socket(s)")),
        virtualization=fields.get("Virtualization") or None,
        hypervisor_vendor=hypervisor_vendor,
        virtualization_type=virtualization_type,
        l1d_cache=fields.get("L1d cache") or None,
        l1i_cache=fields.get("L1i cache") or None,
        l2_cache=fields.get("L2 cache") or None,
        l3_cache=fields.get("L3 cache") or None,
        scope=scope,
        notes=notes,
    )


def inspect_cpu(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
) -> CpuInfo:
    """Inspect CPU details via allow-listed `lscpu -J`."""
    active_runner = runner or CommandRunner()
    result = active_runner.run("lscpu_json")
    return parse_lscpu_json(result.stdout, environment=environment)
