"""Pydantic data models for HardwareGPT telemetry (Phase 1 & Phase 2)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HardwareScope = Literal[
    "wsl_virtual_guest",
    "wsl_paravirtualized",
    "native_linux_host",
    "virtual_machine",
    "unknown",
]

FilesystemClassification = Literal[
    "wsl_virtual_root",
    "windows_host_drive",
    "virtual_or_wsl_runtime",
    "linux_filesystem",
]

AvailabilityStatus = Literal[
    "available",
    "partial",
    "unavailable",
]

GpuAdapterKind = Literal[
    "physical_gpu",
    "wsl_paravirtualized_adapter",
    "virtual_display_adapter",
    "unknown",
]

DispatchStatus = Literal[
    "success",
    "rejected",
    "unavailable",
    "permission_denied",
    "error",
]


class ToolErrorDetail(BaseModel):
    """Safe, structured error payload returned to untrusted callers."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str


class CommandResult(BaseModel):
    """Structured outcome from executing an allow-listed Linux command."""

    model_config = ConfigDict(frozen=True)

    command_id: str
    executable: str
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float


class EnvironmentInfo(BaseModel):
    """Runtime OS and virtualization boundary details."""

    model_config = ConfigDict(frozen=True)

    hostname: str
    kernel_release: str
    kernel_version: str
    architecture: str
    is_wsl: bool
    wsl_version: str | None = None
    hypervisor_vendor: str | None = None
    virtualization_type: str | None = None
    scope: HardwareScope
    scope_note: str


class CpuInfo(BaseModel):
    """CPU topology and capability summary observed from Linux user space."""

    model_config = ConfigDict(frozen=True)

    architecture: str
    model_name: str
    vendor_id: str | None = None
    logical_cpus: int = Field(ge=0)
    cores_per_socket: int | None = Field(default=None, ge=0)
    threads_per_core: int | None = Field(default=None, ge=0)
    sockets: int | None = Field(default=None, ge=0)
    virtualization: str | None = None
    hypervisor_vendor: str | None = None
    virtualization_type: str | None = None
    l1d_cache: str | None = None
    l1i_cache: str | None = None
    l2_cache: str | None = None
    l3_cache: str | None = None
    scope: HardwareScope
    notes: list[str] = Field(default_factory=list)


class MemoryInfo(BaseModel):
    """Memory and swap counters (in bytes) visible to the Linux kernel."""

    model_config = ConfigDict(frozen=True)

    total_bytes: int = Field(ge=0)
    used_bytes: int = Field(ge=0)
    free_bytes: int = Field(ge=0)
    shared_bytes: int = Field(ge=0)
    buffers_cached_bytes: int = Field(ge=0)
    available_bytes: int = Field(ge=0)
    swap_total_bytes: int = Field(ge=0)
    swap_used_bytes: int = Field(ge=0)
    swap_free_bytes: int = Field(ge=0)
    scope: HardwareScope
    notes: list[str] = Field(default_factory=list)


class BlockDeviceInfo(BaseModel):
    """Block device entry reported by lsblk."""

    model_config = ConfigDict(frozen=True)

    name: str
    size_bytes: int = Field(ge=0)
    device_type: str
    mountpoint: str | None = None
    model: str | None = None
    transport: str | None = None
    is_virtual_disk: bool
    children: list[BlockDeviceInfo] = Field(default_factory=list)


class FilesystemMountInfo(BaseModel):
    """Mounted filesystem entry reported by df."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    size_bytes: int = Field(ge=0)
    used_bytes: int = Field(ge=0)
    available_bytes: int = Field(ge=0)
    capacity_percent: str
    classification: FilesystemClassification


class StorageInfo(BaseModel):
    """Combined block device and mounted filesystem inspection result."""

    model_config = ConfigDict(frozen=True)

    block_devices: list[BlockDeviceInfo] = Field(default_factory=list)
    filesystems: list[FilesystemMountInfo] = Field(default_factory=list)
    scope: HardwareScope
    notes: list[str] = Field(default_factory=list)


class GpuDeviceInfo(BaseModel):
    """Sanitized GPU or display adapter record (never includes serials or UUIDs)."""

    model_config = ConfigDict(frozen=True)

    name: str
    vendor: str | None = None
    pci_slot: str | None = None
    pci_class: str | None = None
    pci_ids: str | None = None
    driver: str | None = None
    driver_version: str | None = None
    vram_total_mb: int | None = Field(default=None, ge=1)
    adapter_kind: GpuAdapterKind
    is_virtual_or_paravirtual: bool
    scope: HardwareScope
    source: str


class GpuInfo(BaseModel):
    """GPU and display adapter inspection result."""

    model_config = ConfigDict(frozen=True)

    status: AvailabilityStatus
    physical_gpus: list[GpuDeviceInfo] = Field(default_factory=list)
    virtual_or_paravirtual_adapters: list[GpuDeviceInfo] = Field(default_factory=list)
    dxg_interface_present: bool = False
    scope: HardwareScope
    sources: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None
    notes: list[str] = Field(default_factory=list)


class MemoryModuleInfo(BaseModel):
    """Sanitized physical RAM DIMM/slot metadata (no serial numbers or asset tags)."""

    model_config = ConfigDict(frozen=True)

    slot: str | None = None
    bank_locator: str | None = None
    size_bytes: int | None = Field(default=None, ge=1)
    memory_type: str | None = None
    speed_mts: int | None = Field(default=None, ge=1)
    configured_speed_mts: int | None = Field(default=None, ge=1)
    form_factor: str | None = None
    manufacturer: str | None = None
    populated: bool | None = None


class AdvancedMemoryInfo(BaseModel):
    """Physical RAM slot, type, speed, and capacity metadata where accessible."""

    model_config = ConfigDict(frozen=True)

    status: AvailabilityStatus
    slots_total: int | None = Field(default=None, ge=1)
    slots_populated: int | None = Field(default=None, ge=0)
    max_capacity_bytes: int | None = Field(default=None, ge=1)
    modules: list[MemoryModuleInfo] = Field(default_factory=list)
    scope: HardwareScope
    sources: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None
    notes: list[str] = Field(default_factory=list)


class MotherboardInfo(BaseModel):
    """Motherboard manufacturer and model metadata (no serials or UUIDs)."""

    model_config = ConfigDict(frozen=True)

    status: AvailabilityStatus
    manufacturer: str | None = None
    model: str | None = None
    version: str | None = None
    system_vendor: str | None = None
    system_product: str | None = None
    scope: HardwareScope
    sources: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None
    notes: list[str] = Field(default_factory=list)


class BiosInfo(BaseModel):
    """System BIOS/UEFI firmware metadata (no serials or UUIDs)."""

    model_config = ConfigDict(frozen=True)

    status: AvailabilityStatus
    vendor: str | None = None
    version: str | None = None
    release_date: str | None = None
    scope: HardwareScope
    sources: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None
    notes: list[str] = Field(default_factory=list)


def _default_unavailable_gpu() -> GpuInfo:
    return GpuInfo(
        status="unavailable",
        scope="unknown",
        unavailable_reason="GPU inspection not collected.",
    )


def _default_unavailable_memory_hardware() -> AdvancedMemoryInfo:
    return AdvancedMemoryInfo(
        status="unavailable",
        scope="unknown",
        unavailable_reason="Advanced memory slot inspection not collected.",
    )


def _default_unavailable_motherboard() -> MotherboardInfo:
    return MotherboardInfo(
        status="unavailable",
        scope="unknown",
        unavailable_reason="Motherboard inspection not collected.",
    )


def _default_unavailable_bios() -> BiosInfo:
    return BiosInfo(
        status="unavailable",
        scope="unknown",
        unavailable_reason="BIOS inspection not collected.",
    )


class HardwareSnapshot(BaseModel):
    """Top-level hardware inspection report (Phase 1 + Phase 2)."""

    model_config = ConfigDict(frozen=True)

    collected_at_utc: datetime
    environment: EnvironmentInfo
    cpu: CpuInfo
    memory: MemoryInfo
    storage: StorageInfo
    gpu: GpuInfo = Field(default_factory=_default_unavailable_gpu)
    memory_hardware: AdvancedMemoryInfo = Field(default_factory=_default_unavailable_memory_hardware)
    motherboard: MotherboardInfo = Field(default_factory=_default_unavailable_motherboard)
    bios: BiosInfo = Field(default_factory=_default_unavailable_bios)
    limitations: list[str] = Field(default_factory=list)
