"""Centralized, immutable registry of approved hardware inspection tools.

Tool definitions never accept executable paths, shell strings, arbitrary
filesystem paths, or unrestricted arguments. All input models use
``extra="forbid"`` and ``strict=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict

from hardwaregpt.models import (
    AdvancedMemoryInfo,
    BiosInfo,
    CpuInfo,
    EnvironmentInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.security.privilege import PermissionCategory

ToolAvailabilityState = Literal["available", "partial", "unavailable"]


class NoArgsToolInput(BaseModel):
    """Strict empty input schema rejecting all unexpected or untrusted arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class HardwareSnapshotToolInput(BaseModel):
    """Strict input schema for full hardware snapshot retrieval."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    include_limitations: bool = True


class ToolAvailabilityInfo(BaseModel):
    """Public metadata and availability summary for an approved tool."""

    model_config = ConfigDict(frozen=True)

    tool_id: str
    description: str
    input_schema_name: str
    output_schema_name: str
    required_permission: PermissionCategory
    timeout_seconds: float
    availability: ToolAvailabilityState
    availability_note: str


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Immutable specification of a registered hardware inspection tool."""

    tool_id: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    required_permission: PermissionCategory
    timeout_seconds: float
    required_commands: tuple[str, ...] = ()
    optional_commands: tuple[str, ...] = ()
    approved_paths: tuple[str, ...] = ()


_RAW_TOOL_DEFINITIONS: dict[str, ToolDefinition] = {
    "get_environment_info": ToolDefinition(
        tool_id="get_environment_info",
        description="Inspect OS kernel, architecture, WSL2 guest status, and hypervisor boundary.",
        input_model=NoArgsToolInput,
        output_model=EnvironmentInfo,
        required_permission="unprivileged_read_only",
        timeout_seconds=5.0,
        required_commands=("uname_all", "proc_version", "lscpu_json"),
    ),
    "get_cpu_info": ToolDefinition(
        tool_id="get_cpu_info",
        description="Inspect CPU model, caches, ISA flags context, and VM-visible vCPU topology.",
        input_model=NoArgsToolInput,
        output_model=CpuInfo,
        required_permission="unprivileged_read_only",
        timeout_seconds=5.0,
        required_commands=("uname_all", "proc_version", "lscpu_json"),
    ),
    "get_memory_info": ToolDefinition(
        tool_id="get_memory_info",
        description="Inspect kernel-visible RAM and swap byte counters.",
        input_model=NoArgsToolInput,
        output_model=MemoryInfo,
        required_permission="unprivileged_read_only",
        timeout_seconds=5.0,
        required_commands=("uname_all", "proc_version", "lscpu_json", "free_bytes"),
    ),
    "get_memory_hardware_info": ToolDefinition(
        tool_id="get_memory_hardware_info",
        description="Inspect physical RAM slots, DIMM type, speed, and max capacity where exposed.",
        input_model=NoArgsToolInput,
        output_model=AdvancedMemoryInfo,
        required_permission="restricted_privileged",
        timeout_seconds=10.0,
        required_commands=("lshw_json",),
        optional_commands=("dmidecode_memory",),
    ),
    "get_storage_info": ToolDefinition(
        tool_id="get_storage_info",
        description="Inspect block devices and mounted filesystems with WSL vs host classification.",
        input_model=NoArgsToolInput,
        output_model=StorageInfo,
        required_permission="unprivileged_read_only",
        timeout_seconds=5.0,
        required_commands=("uname_all", "proc_version", "lscpu_json", "lsblk_json", "df_bytes"),
    ),
    "get_gpu_info": ToolDefinition(
        tool_id="get_gpu_info",
        description="Inspect GPU and display adapters with WSL2 paravirtualization distinction.",
        input_model=NoArgsToolInput,
        output_model=GpuInfo,
        required_permission="unprivileged_read_only",
        timeout_seconds=10.0,
        required_commands=("lspci_vmm", "lshw_json"),
        optional_commands=("nvidia_smi_wsl", "nvidia_smi_bin"),
        approved_paths=("wsl_dxg_device",),
    ),
    "get_motherboard_info": ToolDefinition(
        tool_id="get_motherboard_info",
        description="Inspect motherboard manufacturer and model from approved DMI/lshw sources.",
        input_model=NoArgsToolInput,
        output_model=MotherboardInfo,
        required_permission="restricted_privileged",
        timeout_seconds=10.0,
        required_commands=("lshw_json",),
        optional_commands=("dmidecode_baseboard",),
        approved_paths=(
            "dmi_board_vendor",
            "dmi_board_name",
            "dmi_board_version",
            "dmi_sys_vendor",
            "dmi_product_name",
        ),
    ),
    "get_bios_info": ToolDefinition(
        tool_id="get_bios_info",
        description="Inspect BIOS/UEFI vendor, version, and release date from approved sources.",
        input_model=NoArgsToolInput,
        output_model=BiosInfo,
        required_permission="restricted_privileged",
        timeout_seconds=10.0,
        required_commands=("lshw_json",),
        optional_commands=("dmidecode_bios",),
        approved_paths=("dmi_bios_vendor", "dmi_bios_version", "dmi_bios_date"),
    ),
    "get_hardware_snapshot": ToolDefinition(
        tool_id="get_hardware_snapshot",
        description="Collect complete Phase 1 + Phase 2 hardware snapshot using a single lshw pass.",
        input_model=HardwareSnapshotToolInput,
        output_model=HardwareSnapshot,
        required_permission="unprivileged_read_only",
        timeout_seconds=15.0,
        required_commands=(
            "uname_all",
            "proc_version",
            "lscpu_json",
            "free_bytes",
            "lsblk_json",
            "df_bytes",
            "lspci_vmm",
            "lshw_json",
        ),
        optional_commands=(
            "dmidecode_memory",
            "dmidecode_baseboard",
            "dmidecode_bios",
            "nvidia_smi_wsl",
            "nvidia_smi_bin",
        ),
    ),
}

TOOL_REGISTRY: MappingProxyType[str, ToolDefinition] = MappingProxyType(_RAW_TOOL_DEFINITIONS)


def evaluate_tool_availability(
    tool_def: ToolDefinition,
    *,
    runner: CommandRunner | None = None,
    path_reader: ApprovedPathReader | None = None,
) -> ToolAvailabilityInfo:
    """Compute current availability of a registered tool without executing inspectors."""
    active_runner = runner or CommandRunner(verify_executables=False)
    active_reader = path_reader or ApprovedPathReader()

    missing_required = [
        cmd for cmd in tool_def.required_commands if not active_runner.is_available(cmd)
    ]
    if missing_required:
        state: ToolAvailabilityState = "unavailable"
        note = f"Missing required command(s): {', '.join(missing_required)}"
    elif tool_def.required_permission == "restricted_privileged":
        any_dmi_readable = any(
            active_reader.read_text(pid).status == "available"
            for pid in tool_def.approved_paths
            if pid.startswith("dmi_")
        )
        if any_dmi_readable:
            state = "available"
            note = "Unprivileged sysfs DMI attributes are accessible on this host."
        else:
            state = "partial"
            note = (
                "Non-escalating execution only; SMBIOS/DMI tables may be unavailable "
                "inside WSL2 or without /dev/mem read permissions."
            )
    else:
        state = "available"
        note = "All required unprivileged commands are available."

    return ToolAvailabilityInfo(
        tool_id=tool_def.tool_id,
        description=tool_def.description,
        input_schema_name=tool_def.input_model.__name__,
        output_schema_name=tool_def.output_model.__name__,
        required_permission=tool_def.required_permission,
        timeout_seconds=tool_def.timeout_seconds,
        availability=state,
        availability_note=note,
    )


def get_tool_catalog(
    *,
    runner: CommandRunner | None = None,
    path_reader: ApprovedPathReader | None = None,
) -> list[ToolAvailabilityInfo]:
    """Return availability metadata for every approved tool in TOOL_REGISTRY."""
    active_runner = runner or CommandRunner(verify_executables=False)
    active_reader = path_reader or ApprovedPathReader()
    return [
        evaluate_tool_availability(tool_def, runner=active_runner, path_reader=active_reader)
        for tool_def in TOOL_REGISTRY.values()
    ]
