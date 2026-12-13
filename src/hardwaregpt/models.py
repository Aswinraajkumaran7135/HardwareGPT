"""Pydantic data models for HardwareGPT Phase 1 telemetry."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HardwareScope = Literal[
    "wsl_virtual_guest",
    "native_linux_host",
    "unknown",
]

FilesystemClassification = Literal[
    "wsl_virtual_root",
    "windows_host_drive",
    "virtual_or_wsl_runtime",
    "linux_filesystem",
]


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


class HardwareSnapshot(BaseModel):
    """Top-level Phase 1 hardware inspection report."""

    model_config = ConfigDict(frozen=True)

    collected_at_utc: datetime
    environment: EnvironmentInfo
    cpu: CpuInfo
    memory: MemoryInfo
    storage: StorageInfo
    limitations: list[str] = Field(default_factory=list)
