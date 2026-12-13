"""Deterministic hardware data normalization and untrusted string sanitization."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from hardwaregpt.models import (
    FilesystemClassification,
    GpuAdapterKind,
    HardwareScope,
    HardwareSnapshot,
)
from hardwaregpt.normalization.evidence import (
    EvidenceAvailabilityStatus,
    EvidenceFact,
    detect_equivalent_conflicts,
    ensure_utc_timestamp,
    validate_evidence_graph,
)
from hardwaregpt.normalization.units import (
    NormalizedByteSize,
    NormalizedFrequency,
    NormalizedTransferRate,
    UtilizationMetric,
    compute_utilization,
    convert_bytes,
    convert_mib_to_bytes,
    parse_frequency_to_normalized,
    parse_transfer_rate_mts,
)
from hardwaregpt.security.audit_log import sanitize_audit_text

MAX_HW_STRING_LEN: int = 256
MAX_NORMALIZED_BLOCK_DEVICES: int = 32
MAX_NORMALIZED_FILESYSTEMS: int = 40
MAX_NORMALIZED_GPUS: int = 16
MAX_NORMALIZED_MEMORY_MODULES: int = 32
MAX_NOTES_PER_COMPONENT: int = 16

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_BIDI_CONTROLS_RE = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def sanitize_hardware_string(
    raw: str | None,
    *,
    max_len: int = MAX_HW_STRING_LEN,
) -> str | None:
    """Sanitize untrusted hardware-provided strings without altering normal HW names.

    Removes ANSI escape sequences, ASCII control characters, Unicode directional
    override characters, and accidental sensitive identifier tokens.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raw = str(raw)

    cleaned = _ANSI_OSC_RE.sub("", raw)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    cleaned = _BIDI_CONTROLS_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    scrubbed = sanitize_audit_text(cleaned, max_len=max_len)
    return scrubbed


def sanitize_multiline_hardware_string(
    raw: str | None,
    *,
    max_len: int = 4096,
) -> str | None:
    """Sanitize multiline prose/answers while preserving paragraph breaks and bullet newlines."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raw = str(raw)

    cleaned = _ANSI_OSC_RE.sub("", raw)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    cleaned = _BIDI_CONTROLS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    safe_lines: list[str] = []
    blank_streak = 0
    for line in cleaned.split("\n"):
        no_ctrl = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", line)
        normalized_line = re.sub(r"[ \t]+", " ", no_ctrl).strip()
        if not normalized_line:
            blank_streak += 1
            if blank_streak <= 1 and safe_lines:
                safe_lines.append("")
            continue
        blank_streak = 0
        scrubbed_line = sanitize_audit_text(normalized_line, max_len=max_len)
        if scrubbed_line:
            safe_lines.append(scrubbed_line)

    while safe_lines and not safe_lines[-1]:
        safe_lines.pop()

    joined = "\n".join(safe_lines)
    if not joined:
        return None
    return joined[:max_len]


def _sanitize_notes(notes: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for item in notes[:MAX_NOTES_PER_COMPONENT]:
        clean = sanitize_hardware_string(item, max_len=MAX_HW_STRING_LEN)
        if clean:
            out.append(clean)
    return tuple(out)


class NormalizedEnvironment(BaseModel):
    """Normalized execution environment and virtualization boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    hostname: str | None = None
    architecture: str | None = None
    kernel_release: str | None = None
    is_wsl: bool | None = None
    wsl_version: str | None = None
    hypervisor_vendor: str | None = None
    virtualization_type: str | None = None
    scope: HardwareScope
    scope_note: str | None = None
    limitations: tuple[str, ...] = ()


class NormalizedCpu(BaseModel):
    """Normalized CPU metadata without inferring missing frequencies or bare-metal status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    architecture: str | None = None
    model_name: str | None = None
    vendor_id: str | None = None
    logical_cpus: int | None = Field(default=None, ge=1)
    cores_per_socket: int | None = Field(default=None, ge=1)
    threads_per_core: int | None = Field(default=None, ge=1)
    sockets: int | None = Field(default=None, ge=1)
    reported_frequency: NormalizedFrequency | None = None
    virtualization: str | None = None
    hypervisor_vendor: str | None = None
    l1d_cache: str | None = None
    l1i_cache: str | None = None
    l2_cache: str | None = None
    l3_cache: str | None = None
    scope: HardwareScope
    limitations: tuple[str, ...] = ()


class NormalizedMemory(BaseModel):
    """Normalized kernel/guest RAM and swap metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    is_virtual_guest_memory: bool | None = None
    total: NormalizedByteSize | None = None
    used: NormalizedByteSize | None = None
    free: NormalizedByteSize | None = None
    available: NormalizedByteSize | None = None
    buffers_cached: NormalizedByteSize | None = None
    ram_utilization: UtilizationMetric | None = None
    swap_total: NormalizedByteSize | None = None
    swap_used: NormalizedByteSize | None = None
    swap_free: NormalizedByteSize | None = None
    swap_utilization: UtilizationMetric | None = None
    scope: HardwareScope
    limitations: tuple[str, ...] = ()


class NormalizedMemoryModule(BaseModel):
    """Normalized physical RAM module without sensitive identifiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: str | None = None
    bank_locator: str | None = None
    size: NormalizedByteSize | None = None
    memory_type: str | None = None
    transfer_rate: NormalizedTransferRate | None = None
    configured_transfer_rate: NormalizedTransferRate | None = None
    form_factor: str | None = None
    manufacturer: str | None = None
    populated: bool | None = None


class NormalizedMemoryHardware(BaseModel):
    """Normalized physical RAM slot, speed, and maximum capacity metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    slots_total: int | None = Field(default=None, ge=1)
    slots_populated: int | None = Field(default=None, ge=0)
    max_capacity: NormalizedByteSize | None = None
    modules: tuple[NormalizedMemoryModule, ...] = ()
    omitted_modules_count: int = Field(default=0, ge=0)
    scope: HardwareScope
    unavailable_reason: str | None = None
    limitations: tuple[str, ...] = ()


class NormalizedBlockDevice(BaseModel):
    """Normalized block device metadata distinguishing virtual disks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    size: NormalizedByteSize
    device_type: str
    mountpoint: str | None = None
    model: str | None = None
    transport: str | None = None
    is_virtual_disk: bool


class NormalizedFilesystem(BaseModel):
    """Normalized mounted filesystem with exact byte size and utilization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    target: str
    classification: FilesystemClassification
    size: NormalizedByteSize
    used: NormalizedByteSize
    available: NormalizedByteSize
    utilization: UtilizationMetric


class NormalizedStorage(BaseModel):
    """Normalized storage overview separating virtual disks from host drive mounts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    block_devices: tuple[NormalizedBlockDevice, ...] = ()
    filesystems: tuple[NormalizedFilesystem, ...] = ()
    omitted_block_devices_count: int = Field(default=0, ge=0)
    omitted_filesystems_count: int = Field(default=0, ge=0)
    scope: HardwareScope
    limitations: tuple[str, ...] = ()


class NormalizedGpuDevice(BaseModel):
    """Normalized GPU or virtual/paravirtual display adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    vendor: str | None = None
    pci_slot: str | None = None
    pci_class: str | None = None
    pci_ids: str | None = None
    driver: str | None = None
    driver_version: str | None = None
    reported_vram_mib: int | None = Field(default=None, ge=1)
    vram_size: NormalizedByteSize | None = None
    adapter_kind: GpuAdapterKind
    is_virtual_or_paravirtual: bool
    scope: HardwareScope
    source: str


class NormalizedGpu(BaseModel):
    """Normalized GPU inspection result preserving virtual vs physical separation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    physical_gpus: tuple[NormalizedGpuDevice, ...] = ()
    virtual_or_paravirtual_adapters: tuple[NormalizedGpuDevice, ...] = ()
    dxg_interface_present: bool | None = None
    physical_gpu_presence_note: str | None = None
    scope: HardwareScope
    sources: tuple[str, ...] = ()
    unavailable_reason: str | None = None
    limitations: tuple[str, ...] = ()


class NormalizedMotherboard(BaseModel):
    """Normalized motherboard manufacturer and model metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    manufacturer: str | None = None
    model: str | None = None
    version: str | None = None
    system_vendor: str | None = None
    system_product: str | None = None
    scope: HardwareScope
    sources: tuple[str, ...] = ()
    unavailable_reason: str | None = None
    limitations: tuple[str, ...] = ()


class NormalizedBios(BaseModel):
    """Normalized BIOS/UEFI vendor, version, and release date metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    availability_status: EvidenceAvailabilityStatus
    vendor: str | None = None
    version: str | None = None
    release_date: str | None = None
    scope: HardwareScope
    sources: tuple[str, ...] = ()
    unavailable_reason: str | None = None
    limitations: tuple[str, ...] = ()


class NormalizedHardwareReport(BaseModel):
    """Complete deterministic normalized hardware report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_timestamp: datetime
    inspected_components: tuple[str, ...]
    environment: NormalizedEnvironment
    cpu: NormalizedCpu
    memory: NormalizedMemory
    memory_hardware: NormalizedMemoryHardware
    storage: NormalizedStorage
    gpu: NormalizedGpu
    motherboard: NormalizedMotherboard
    bios: NormalizedBios
    limitations: tuple[str, ...] = ()


def _make_fact(
    *,
    fact_id: str,
    component: str,
    attribute: str,
    value: str | int | float | bool | None,
    unit: str | None,
    fact_kind: str,
    source: str,
    scope: HardwareScope,
    availability_status: EvidenceAvailabilityStatus,
    ts: datetime,
    derived_from: tuple[str, ...] = (),
    limitations: tuple[str, ...] = (),
) -> EvidenceFact:
    safe_val: str | int | float | bool | None = (
        sanitize_hardware_string(value) if isinstance(value, str) else value
    )
    return EvidenceFact(
        fact_id=fact_id,
        component=component,  # type: ignore[arg-type]
        attribute=attribute,
        value=safe_val,
        unit=unit,
        fact_kind=fact_kind,  # type: ignore[arg-type]
        derived_from=derived_from,
        source=sanitize_hardware_string(source, max_len=128) or "unknown",
        scope=scope,
        availability_status=availability_status,
        observation_timestamp=ts,
        limitations=_sanitize_notes(limitations),
    )


def normalize_hardware_snapshot(
    snapshot: HardwareSnapshot,
    *,
    inspected_components: Sequence[str] | None = None,
    cpu_reported_frequency: str | int | float | None = None,
    extra_observations: Sequence[EvidenceFact] = (),
) -> tuple[NormalizedHardwareReport, tuple[EvidenceFact, ...]]:
    """Normalize a HardwareSnapshot deterministically and build validated EvidenceFacts."""
    obs_ts = ensure_utc_timestamp(snapshot.collected_at_utc)
    all_components = (
        "environment",
        "cpu",
        "memory",
        "memory_hardware",
        "storage",
        "gpu",
        "motherboard",
        "bios",
    )
    active_set = set(all_components if inspected_components is None else inspected_components)
    active_tuple = tuple(c for c in all_components if c in active_set)

    facts: list[EvidenceFact] = []
    env = snapshot.environment
    env_scope = env.scope

    # 1. Environment
    if "environment" in active_set:
        norm_env = NormalizedEnvironment(
            availability_status="available",
            hostname=sanitize_hardware_string(env.hostname),
            architecture=sanitize_hardware_string(env.architecture),
            kernel_release=sanitize_hardware_string(env.kernel_release),
            is_wsl=env.is_wsl,
            wsl_version=sanitize_hardware_string(env.wsl_version),
            hypervisor_vendor=sanitize_hardware_string(env.hypervisor_vendor),
            virtualization_type=sanitize_hardware_string(env.virtualization_type),
            scope=env_scope,
            scope_note=sanitize_hardware_string(env.scope_note),
            limitations=(sanitize_hardware_string(env.scope_note),) if env.scope_note else (),
        )
        facts.extend(
            [
                _make_fact(
                    fact_id="environment.scope",
                    component="environment",
                    attribute="hardware_scope",
                    value=env_scope,
                    unit=None,
                    fact_kind="directly_observed",
                    source="uname+proc_version+lscpu",
                    scope=env_scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="environment.is_wsl",
                    component="environment",
                    attribute="is_wsl",
                    value=env.is_wsl,
                    unit=None,
                    fact_kind="directly_observed",
                    source="uname+proc_version",
                    scope=env_scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="environment.architecture",
                    component="environment",
                    attribute="architecture",
                    value=norm_env.architecture,
                    unit=None,
                    fact_kind="directly_observed",
                    source="uname",
                    scope=env_scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="environment.hostname",
                    component="environment",
                    attribute="hostname",
                    value=norm_env.hostname,
                    unit=None,
                    fact_kind="directly_observed" if norm_env.hostname else "unknown",
                    source="uname",
                    scope=env_scope,
                    availability_status="available" if norm_env.hostname else "unknown",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="environment.kernel_release",
                    component="environment",
                    attribute="kernel_release",
                    value=norm_env.kernel_release,
                    unit=None,
                    fact_kind="directly_observed" if norm_env.kernel_release else "unknown",
                    source="uname",
                    scope=env_scope,
                    availability_status="available" if norm_env.kernel_release else "unknown",
                    ts=obs_ts,
                ),
            ]
        )
        if norm_env.wsl_version:
            facts.append(
                _make_fact(
                    fact_id="environment.wsl_version",
                    component="environment",
                    attribute="wsl_version",
                    value=norm_env.wsl_version,
                    unit=None,
                    fact_kind="directly_observed",
                    source="uname+proc_version",
                    scope=env_scope,
                    availability_status="available",
                    ts=obs_ts,
                )
            )
        if norm_env.hypervisor_vendor:
            facts.append(
                _make_fact(
                    fact_id="environment.hypervisor_vendor",
                    component="environment",
                    attribute="hypervisor_vendor",
                    value=norm_env.hypervisor_vendor,
                    unit=None,
                    fact_kind="directly_observed",
                    source="lscpu",
                    scope=env_scope,
                    availability_status="available",
                    ts=obs_ts,
                )
            )
    else:
        norm_env = NormalizedEnvironment(
            availability_status="not_inspected",
            scope="unknown",
        )

    # 2. CPU
    if "cpu" in active_set:
        cpu = snapshot.cpu
        norm_freq = (
            parse_frequency_to_normalized(cpu_reported_frequency, default_unit="MHz")
            if cpu_reported_frequency is not None
            else None
        )
        cpu_limits = _sanitize_notes(cpu.notes)
        logical_val = cpu.logical_cpus if cpu.logical_cpus > 0 else None
        norm_cpu = NormalizedCpu(
            availability_status="available" if logical_val is not None else "partial",
            architecture=sanitize_hardware_string(cpu.architecture),
            model_name=sanitize_hardware_string(cpu.model_name),
            vendor_id=sanitize_hardware_string(cpu.vendor_id),
            logical_cpus=logical_val,
            cores_per_socket=cpu.cores_per_socket if (cpu.cores_per_socket or 0) > 0 else None,
            threads_per_core=cpu.threads_per_core if (cpu.threads_per_core or 0) > 0 else None,
            sockets=cpu.sockets if (cpu.sockets or 0) > 0 else None,
            reported_frequency=norm_freq,
            virtualization=sanitize_hardware_string(cpu.virtualization),
            hypervisor_vendor=sanitize_hardware_string(cpu.hypervisor_vendor),
            l1d_cache=sanitize_hardware_string(cpu.l1d_cache),
            l1i_cache=sanitize_hardware_string(cpu.l1i_cache),
            l2_cache=sanitize_hardware_string(cpu.l2_cache),
            l3_cache=sanitize_hardware_string(cpu.l3_cache),
            scope=cpu.scope,
            limitations=cpu_limits,
        )
        facts.extend(
            [
                _make_fact(
                    fact_id="cpu.model_name",
                    component="cpu",
                    attribute="model_name",
                    value=norm_cpu.model_name,
                    unit=None,
                    fact_kind="directly_observed" if norm_cpu.model_name else "unknown",
                    source="lscpu",
                    scope=cpu.scope,
                    availability_status="available" if norm_cpu.model_name else "unknown",
                    ts=obs_ts,
                    limitations=cpu_limits,
                ),
                _make_fact(
                    fact_id="cpu.logical_cpus",
                    component="cpu",
                    attribute="logical_cpus",
                    value=norm_cpu.logical_cpus,
                    unit="count",
                    fact_kind="directly_observed" if norm_cpu.logical_cpus is not None else "unknown",
                    source="lscpu",
                    scope=cpu.scope,
                    availability_status="available" if norm_cpu.logical_cpus is not None else "unknown",
                    ts=obs_ts,
                    limitations=cpu_limits,
                ),
                _make_fact(
                    fact_id="cpu.architecture",
                    component="cpu",
                    attribute="architecture",
                    value=norm_cpu.architecture,
                    unit=None,
                    fact_kind="directly_observed" if norm_cpu.architecture else "unknown",
                    source="lscpu",
                    scope=cpu.scope,
                    availability_status="available" if norm_cpu.architecture else "unknown",
                    ts=obs_ts,
                ),
            ]
        )
        for attr_name, fact_val, unit_str in (
            ("vendor_id", norm_cpu.vendor_id, None),
            ("cores_per_socket", norm_cpu.cores_per_socket, "count"),
            ("threads_per_core", norm_cpu.threads_per_core, "count"),
            ("sockets", norm_cpu.sockets, "count"),
            ("l1d_cache", norm_cpu.l1d_cache, None),
            ("l1i_cache", norm_cpu.l1i_cache, None),
            ("l2_cache", norm_cpu.l2_cache, None),
            ("l3_cache", norm_cpu.l3_cache, None),
            ("hypervisor_vendor", norm_cpu.hypervisor_vendor, None),
        ):
            if fact_val is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"cpu.{attr_name}",
                        component="cpu",
                        attribute=attr_name,
                        value=fact_val,
                        unit=unit_str,
                        fact_kind="directly_observed",
                        source="lscpu",
                        scope=cpu.scope,
                        availability_status="available",
                        ts=obs_ts,
                        limitations=cpu_limits if attr_name in ("cores_per_socket", "threads_per_core", "sockets") else (),
                    )
                )
        if norm_freq is not None:
            facts.append(
                _make_fact(
                    fact_id="cpu.frequency_mhz",
                    component="cpu",
                    attribute="reported_frequency",
                    value=norm_freq.mhz,
                    unit="MHz",
                    fact_kind="directly_observed",
                    source="lscpu",
                    scope=cpu.scope,
                    availability_status="available",
                    ts=obs_ts,
                )
            )
    else:
        norm_cpu = NormalizedCpu(availability_status="not_inspected", scope="unknown")

    # 3. Guest / Kernel Memory
    if "memory" in active_set:
        mem = snapshot.memory
        mem_limits = _sanitize_notes(mem.notes)
        total_b = convert_bytes(mem.total_bytes)
        used_b = convert_bytes(mem.used_bytes)
        free_b = convert_bytes(mem.free_bytes)
        avail_b = convert_bytes(mem.available_bytes)
        buf_b = convert_bytes(mem.buffers_cached_bytes)
        ram_util = compute_utilization(mem.used_bytes, mem.total_bytes)
        swap_total_b = convert_bytes(mem.swap_total_bytes)
        swap_used_b = convert_bytes(mem.swap_used_bytes)
        swap_free_b = convert_bytes(mem.swap_free_bytes)
        swap_util = compute_utilization(mem.swap_used_bytes, mem.swap_total_bytes)

        norm_mem = NormalizedMemory(
            availability_status="available",
            is_virtual_guest_memory=(mem.scope in ("wsl_virtual_guest", "virtual_machine")),
            total=total_b,
            used=used_b,
            free=free_b,
            available=avail_b,
            buffers_cached=buf_b,
            ram_utilization=ram_util,
            swap_total=swap_total_b,
            swap_used=swap_used_b,
            swap_free=swap_free_b,
            swap_utilization=swap_util,
            scope=mem.scope,
            limitations=mem_limits,
        )
        facts.extend(
            [
                _make_fact(
                    fact_id="memory.guest.total_bytes",
                    component="memory",
                    attribute="total_bytes",
                    value=total_b.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="free",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=mem_limits,
                ),
                _make_fact(
                    fact_id="memory.guest.total_gib",
                    component="memory",
                    attribute="total_gib",
                    value=total_b.binary_gib,
                    unit="GiB",
                    fact_kind="derived",
                    derived_from=("memory.guest.total_bytes",),
                    source="units.convert_bytes",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=mem_limits,
                ),
                _make_fact(
                    fact_id="memory.guest.used_bytes",
                    component="memory",
                    attribute="used_bytes",
                    value=used_b.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="free",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="memory.guest.available_bytes",
                    component="memory",
                    attribute="available_bytes",
                    value=avail_b.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="free",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=mem_limits,
                ),
                _make_fact(
                    fact_id="memory.guest.available_gib",
                    component="memory",
                    attribute="available_gib",
                    value=avail_b.binary_gib,
                    unit="GiB",
                    fact_kind="derived",
                    derived_from=("memory.guest.available_bytes",),
                    source="units.convert_bytes",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=mem_limits,
                ),
                _make_fact(
                    fact_id="memory.guest.buffers_cached_bytes",
                    component="memory",
                    attribute="buffers_cached_bytes",
                    value=buf_b.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="free",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="memory.guest.swap_total_bytes",
                    component="memory",
                    attribute="swap_total_bytes",
                    value=swap_total_b.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="free",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=mem_limits,
                ),
                _make_fact(
                    fact_id="memory.guest.swap_total_gib",
                    component="memory",
                    attribute="swap_total_gib",
                    value=swap_total_b.binary_gib,
                    unit="GiB",
                    fact_kind="derived",
                    derived_from=("memory.guest.swap_total_bytes",),
                    source="units.convert_bytes",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
                _make_fact(
                    fact_id="memory.guest.swap_used_bytes",
                    component="memory",
                    attribute="swap_used_bytes",
                    value=swap_used_b.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="free",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                ),
            ]
        )
        if ram_util.percent is not None:
            facts.append(
                _make_fact(
                    fact_id="memory.guest.utilization_percent",
                    component="memory",
                    attribute="utilization_percent",
                    value=ram_util.percent,
                    unit="percent",
                    fact_kind="derived",
                    derived_from=("memory.guest.used_bytes", "memory.guest.total_bytes"),
                    source="units.compute_utilization",
                    scope=mem.scope,
                    availability_status="available",
                    ts=obs_ts,
                )
            )
    else:
        norm_mem = NormalizedMemory(availability_status="not_inspected", scope="unknown")

    # 4. Physical RAM Hardware (slots, DIMMs, speed, max capacity)
    if "memory_hardware" in active_set:
        mh = snapshot.memory_hardware
        mh_limits = _sanitize_notes(mh.notes)
        max_cap_norm = convert_bytes(mh.max_capacity_bytes) if mh.max_capacity_bytes is not None else None
        norm_mods: list[NormalizedMemoryModule] = []
        for idx, mod in enumerate(mh.modules[:MAX_NORMALIZED_MEMORY_MODULES]):
            # Only represent MT/s transfer rate explicitly when reported.
            tr = parse_transfer_rate_mts(mod.speed_mts) if mod.speed_mts is not None else None
            cfg_tr = (
                parse_transfer_rate_mts(mod.configured_speed_mts)
                if mod.configured_speed_mts is not None
                else None
            )
            mod_size = convert_bytes(mod.size_bytes) if mod.size_bytes is not None else None
            norm_mods.append(
                NormalizedMemoryModule(
                    slot=sanitize_hardware_string(mod.slot, max_len=64),
                    bank_locator=sanitize_hardware_string(mod.bank_locator, max_len=64),
                    size=mod_size,
                    memory_type=sanitize_hardware_string(mod.memory_type, max_len=32),
                    transfer_rate=tr,
                    configured_transfer_rate=cfg_tr,
                    form_factor=sanitize_hardware_string(mod.form_factor, max_len=32),
                    manufacturer=sanitize_hardware_string(mod.manufacturer, max_len=64),
                    populated=mod.populated,
                )
            )
            if mod_size is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"memory_hardware.module.{idx}.size_bytes",
                        component="memory_hardware",
                        attribute=f"module_{idx}_size_bytes",
                        value=mod_size.raw_bytes,
                        unit="bytes",
                        fact_kind="directly_observed",
                        source="+".join(mh.sources) or "smbios",
                        scope=mh.scope,
                        availability_status=mh.status,
                        ts=obs_ts,
                    )
                )
                facts.append(
                    _make_fact(
                        fact_id=f"memory_hardware.module.{idx}.size_gib",
                        component="memory_hardware",
                        attribute=f"module_{idx}_size_gib",
                        value=mod_size.binary_gib,
                        unit="GiB",
                        fact_kind="derived",
                        derived_from=(f"memory_hardware.module.{idx}.size_bytes",),
                        source="units.convert_bytes",
                        scope=mh.scope,
                        availability_status=mh.status,
                        ts=obs_ts,
                    )
                )
            if norm_mods[-1].memory_type is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"memory_hardware.module.{idx}.memory_type",
                        component="memory_hardware",
                        attribute=f"module_{idx}_memory_type",
                        value=norm_mods[-1].memory_type,
                        unit=None,
                        fact_kind="directly_observed",
                        source="+".join(mh.sources) or "smbios",
                        scope=mh.scope,
                        availability_status=mh.status,
                        ts=obs_ts,
                    )
                )
            if tr is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"memory_hardware.module.{idx}.transfer_rate_mts",
                        component="memory_hardware",
                        attribute=f"module_{idx}_transfer_rate_mts",
                        value=tr.mts,
                        unit="MT/s",
                        fact_kind="directly_observed",
                        source="+".join(mh.sources) or "smbios",
                        scope=mh.scope,
                        availability_status=mh.status,
                        ts=obs_ts,
                    )
                )
            if norm_mods[-1].manufacturer is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"memory_hardware.module.{idx}.manufacturer",
                        component="memory_hardware",
                        attribute=f"module_{idx}_manufacturer",
                        value=norm_mods[-1].manufacturer,
                        unit=None,
                        fact_kind="directly_observed",
                        source="+".join(mh.sources) or "smbios",
                        scope=mh.scope,
                        availability_status=mh.status,
                        ts=obs_ts,
                    )
                )
        omitted_mods = max(0, len(mh.modules) - len(norm_mods))
        norm_mh = NormalizedMemoryHardware(
            availability_status=mh.status,
            slots_total=mh.slots_total,
            slots_populated=mh.slots_populated,
            max_capacity=max_cap_norm,
            modules=tuple(norm_mods),
            omitted_modules_count=omitted_mods,
            scope=mh.scope,
            unavailable_reason=sanitize_hardware_string(mh.unavailable_reason),
            limitations=mh_limits,
        )
        facts.append(
            _make_fact(
                fact_id="memory_hardware.slots_total",
                component="memory_hardware",
                attribute="slots_total",
                value=mh.slots_total,
                unit="slots" if mh.slots_total is not None else None,
                fact_kind="directly_observed" if mh.slots_total is not None else "unavailable",
                source="+".join(mh.sources) or "smbios",
                scope=mh.scope,
                availability_status=mh.status,
                ts=obs_ts,
                limitations=((norm_mh.unavailable_reason,) if norm_mh.unavailable_reason else mh_limits),
            )
        )
        facts.append(
            _make_fact(
                fact_id="memory_hardware.slots_populated",
                component="memory_hardware",
                attribute="slots_populated",
                value=mh.slots_populated,
                unit="slots" if mh.slots_populated is not None else None,
                fact_kind="directly_observed" if mh.slots_populated is not None else "unavailable",
                source="+".join(mh.sources) or "smbios",
                scope=mh.scope,
                availability_status=mh.status if mh.slots_populated is not None else "unavailable",
                ts=obs_ts,
                limitations=((norm_mh.unavailable_reason,) if norm_mh.unavailable_reason else mh_limits),
            )
        )
        facts.append(
            _make_fact(
                fact_id="memory_hardware.max_capacity_bytes",
                component="memory_hardware",
                attribute="max_capacity_bytes",
                value=max_cap_norm.raw_bytes if max_cap_norm is not None else None,
                unit="bytes" if max_cap_norm is not None else None,
                fact_kind="directly_observed" if max_cap_norm is not None else "unavailable",
                source="+".join(mh.sources) or "smbios",
                scope=mh.scope,
                availability_status="available" if max_cap_norm is not None else "unavailable",
                ts=obs_ts,
                limitations=((norm_mh.unavailable_reason,) if norm_mh.unavailable_reason else mh_limits),
            )
        )
        if max_cap_norm is not None:
            facts.append(
                _make_fact(
                    fact_id="memory_hardware.max_capacity_gib",
                    component="memory_hardware",
                    attribute="max_capacity_gib",
                    value=max_cap_norm.binary_gib,
                    unit="GiB",
                    fact_kind="derived",
                    derived_from=("memory_hardware.max_capacity_bytes",),
                    source="units.convert_bytes",
                    scope=mh.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=mh_limits,
                )
            )
    else:
        norm_mh = NormalizedMemoryHardware(availability_status="not_inspected", scope="unknown")

    # 5. Storage
    if "storage" in active_set:
        st = snapshot.storage
        st_limits = _sanitize_notes(st.notes)
        norm_devs: list[NormalizedBlockDevice] = []
        for idx, dev in enumerate(st.block_devices[:MAX_NORMALIZED_BLOCK_DEVICES]):
            dev_size = convert_bytes(dev.size_bytes)
            norm_dev = NormalizedBlockDevice(
                name=sanitize_hardware_string(dev.name, max_len=64) or f"disk{idx}",
                size=dev_size,
                device_type=sanitize_hardware_string(dev.device_type, max_len=32) or "unknown",
                mountpoint=sanitize_hardware_string(dev.mountpoint, max_len=128),
                model=sanitize_hardware_string(dev.model, max_len=128),
                transport=sanitize_hardware_string(dev.transport, max_len=32),
                is_virtual_disk=dev.is_virtual_disk,
            )
            norm_devs.append(norm_dev)
            facts.append(
                _make_fact(
                    fact_id=f"storage.block.{idx}.size_bytes",
                    component="storage",
                    attribute=f"block_{norm_dev.name}_size_bytes",
                    value=dev_size.raw_bytes,
                    unit="bytes",
                    fact_kind="directly_observed",
                    source="lsblk",
                    scope=st.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=("Virtual disk capacity does not equal physical SSD capacity.",)
                    if dev.is_virtual_disk
                    else (),
                )
            )
            facts.append(
                _make_fact(
                    fact_id=f"storage.block.{idx}.size_gib",
                    component="storage",
                    attribute=f"block_{norm_dev.name}_size_gib",
                    value=dev_size.binary_gib,
                    unit="GiB",
                    fact_kind="derived",
                    derived_from=(f"storage.block.{idx}.size_bytes",),
                    source="units.convert_bytes",
                    scope=st.scope,
                    availability_status="available",
                    ts=obs_ts,
                    limitations=("Virtual disk capacity does not equal physical SSD capacity.",)
                    if dev.is_virtual_disk
                    else (),
                )
            )
            facts.append(
                _make_fact(
                    fact_id=f"storage.block.{idx}.is_virtual_disk",
                    component="storage",
                    attribute=f"block_{norm_dev.name}_is_virtual_disk",
                    value=norm_dev.is_virtual_disk,
                    unit=None,
                    fact_kind="directly_observed",
                    source="lsblk",
                    scope=st.scope,
                    availability_status="available",
                    ts=obs_ts,
                )
            )

        # Sort filesystems so primary roots and Windows host drives come before runtime tmpfs mounts.
        priority_order = {
            "wsl_virtual_root": 0,
            "linux_filesystem": 1,
            "windows_host_drive": 2,
            "virtual_or_wsl_runtime": 3,
        }
        sorted_fs = sorted(
            st.filesystems,
            key=lambda item: (priority_order.get(item.classification, 9), item.target),
        )
        norm_fs_list: list[NormalizedFilesystem] = []
        for idx, fs in enumerate(sorted_fs[:MAX_NORMALIZED_FILESYSTEMS]):
            sz = convert_bytes(fs.size_bytes)
            us = convert_bytes(fs.used_bytes)
            av = convert_bytes(fs.available_bytes)
            ut = compute_utilization(fs.used_bytes, fs.size_bytes)
            norm_fs = NormalizedFilesystem(
                source=sanitize_hardware_string(fs.source, max_len=128) or "unknown",
                target=sanitize_hardware_string(fs.target, max_len=128) or "/",
                classification=fs.classification,
                size=sz,
                used=us,
                available=av,
                utilization=ut,
            )
            norm_fs_list.append(norm_fs)
            if fs.classification in ("wsl_virtual_root", "linux_filesystem", "windows_host_drive"):
                facts.extend(
                    [
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.size_bytes",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_size_bytes",
                            value=sz.raw_bytes,
                            unit="bytes",
                            fact_kind="directly_observed",
                            source="df",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.size_gib",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_size_gib",
                            value=sz.binary_gib,
                            unit="GiB",
                            fact_kind="derived",
                            derived_from=(f"storage.fs.{idx}.size_bytes",),
                            source="units.convert_bytes",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.used_bytes",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_used_bytes",
                            value=us.raw_bytes,
                            unit="bytes",
                            fact_kind="directly_observed",
                            source="df",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.available_bytes",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_available_bytes",
                            value=av.raw_bytes,
                            unit="bytes",
                            fact_kind="directly_observed",
                            source="df",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.available_gib",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_available_gib",
                            value=av.binary_gib,
                            unit="GiB",
                            fact_kind="derived",
                            derived_from=(f"storage.fs.{idx}.available_bytes",),
                            source="units.convert_bytes",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.classification",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_classification",
                            value=fs.classification,
                            unit=None,
                            fact_kind="directly_observed",
                            source="df",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                    ]
                )
                if ut.percent is not None:
                    facts.append(
                        _make_fact(
                            fact_id=f"storage.fs.{idx}.utilization_percent",
                            component="storage",
                            attribute=f"mount_{norm_fs.target}_utilization_percent",
                            value=ut.percent,
                            unit="percent",
                            fact_kind="derived",
                            derived_from=(
                                f"storage.fs.{idx}.used_bytes",
                                f"storage.fs.{idx}.size_bytes",
                            ),
                            source="units.compute_utilization",
                            scope=st.scope,
                            availability_status="available",
                            ts=obs_ts,
                        )
                    )

        norm_storage = NormalizedStorage(
            availability_status="available" if (norm_devs or norm_fs_list) else "unavailable",
            block_devices=tuple(norm_devs),
            filesystems=tuple(norm_fs_list),
            omitted_block_devices_count=max(0, len(st.block_devices) - len(norm_devs)),
            omitted_filesystems_count=max(0, len(sorted_fs) - len(norm_fs_list)),
            scope=st.scope,
            limitations=st_limits,
        )
    else:
        norm_storage = NormalizedStorage(availability_status="not_inspected", scope="unknown")

    # 6. GPU
    if "gpu" in active_set:
        gpu = snapshot.gpu
        gpu_limits = _sanitize_notes(gpu.notes)
        phys_list: list[NormalizedGpuDevice] = []
        for idx, dev in enumerate(gpu.physical_gpus[:MAX_NORMALIZED_GPUS]):
            vram_bytes_norm = (
                convert_bytes(convert_mib_to_bytes(dev.vram_total_mb))
                if dev.vram_total_mb is not None
                else None
            )
            norm_dev = NormalizedGpuDevice(
                name=sanitize_hardware_string(dev.name) or "Unknown GPU",
                vendor=sanitize_hardware_string(dev.vendor),
                pci_slot=sanitize_hardware_string(dev.pci_slot, max_len=32),
                pci_class=sanitize_hardware_string(dev.pci_class, max_len=64),
                pci_ids=sanitize_hardware_string(dev.pci_ids, max_len=16),
                driver=sanitize_hardware_string(dev.driver, max_len=64),
                driver_version=sanitize_hardware_string(dev.driver_version, max_len=64),
                reported_vram_mib=dev.vram_total_mb,
                vram_size=vram_bytes_norm,
                adapter_kind=dev.adapter_kind,
                is_virtual_or_paravirtual=dev.is_virtual_or_paravirtual,
                scope=dev.scope,
                source=sanitize_hardware_string(dev.source, max_len=64) or "unknown",
            )
            phys_list.append(norm_dev)
            facts.append(
                _make_fact(
                    fact_id=f"gpu.physical.{idx}.name",
                    component="gpu",
                    attribute=f"physical_gpu_{idx}_name",
                    value=norm_dev.name,
                    unit=None,
                    fact_kind="directly_observed",
                    source=norm_dev.source,
                    scope=norm_dev.scope,
                    availability_status="available",
                    ts=obs_ts,
                )
            )
            if norm_dev.vendor is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"gpu.physical.{idx}.vendor",
                        component="gpu",
                        attribute=f"physical_gpu_{idx}_vendor",
                        value=norm_dev.vendor,
                        unit=None,
                        fact_kind="directly_observed",
                        source=norm_dev.source,
                        scope=norm_dev.scope,
                        availability_status="available",
                        ts=obs_ts,
                    )
                )
            if norm_dev.driver is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"gpu.physical.{idx}.driver",
                        component="gpu",
                        attribute=f"physical_gpu_{idx}_driver",
                        value=norm_dev.driver,
                        unit=None,
                        fact_kind="directly_observed",
                        source=norm_dev.source,
                        scope=norm_dev.scope,
                        availability_status="available",
                        ts=obs_ts,
                    )
                )
            if norm_dev.driver_version is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"gpu.physical.{idx}.driver_version",
                        component="gpu",
                        attribute=f"physical_gpu_{idx}_driver_version",
                        value=norm_dev.driver_version,
                        unit=None,
                        fact_kind="directly_observed",
                        source=norm_dev.source,
                        scope=norm_dev.scope,
                        availability_status="available",
                        ts=obs_ts,
                    )
                )
            if dev.vram_total_mb is not None and vram_bytes_norm is not None:
                facts.extend(
                    [
                        _make_fact(
                            fact_id=f"gpu.physical.{idx}.vram_mib",
                            component="gpu",
                            attribute=f"physical_gpu_{idx}_vram_mib",
                            value=dev.vram_total_mb,
                            unit="MiB",
                            fact_kind="directly_observed",
                            source=norm_dev.source,
                            scope=norm_dev.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                        _make_fact(
                            fact_id=f"gpu.physical.{idx}.vram_gib",
                            component="gpu",
                            attribute=f"physical_gpu_{idx}_vram_gib",
                            value=vram_bytes_norm.binary_gib,
                            unit="GiB",
                            fact_kind="derived",
                            derived_from=(f"gpu.physical.{idx}.vram_mib",),
                            source="units.convert_mib_to_bytes",
                            scope=norm_dev.scope,
                            availability_status="available",
                            ts=obs_ts,
                        ),
                    ]
                )

        virt_list: list[NormalizedGpuDevice] = []
        for idx, dev in enumerate(gpu.virtual_or_paravirtual_adapters[:MAX_NORMALIZED_GPUS]):
            norm_v = NormalizedGpuDevice(
                name=sanitize_hardware_string(dev.name) or "Virtual Adapter",
                vendor=sanitize_hardware_string(dev.vendor),
                pci_slot=sanitize_hardware_string(dev.pci_slot, max_len=32),
                pci_class=sanitize_hardware_string(dev.pci_class, max_len=64),
                pci_ids=sanitize_hardware_string(dev.pci_ids, max_len=16),
                driver=sanitize_hardware_string(dev.driver, max_len=64),
                driver_version=sanitize_hardware_string(dev.driver_version, max_len=64),
                reported_vram_mib=None,
                vram_size=None,
                adapter_kind=dev.adapter_kind,
                is_virtual_or_paravirtual=True,
                scope=dev.scope,
                source=sanitize_hardware_string(dev.source, max_len=64) or "unknown",
            )
            virt_list.append(norm_v)
            facts.append(
                _make_fact(
                    fact_id=f"gpu.virtual.{idx}.name",
                    component="gpu",
                    attribute=f"virtual_adapter_{idx}_name",
                    value=norm_v.name,
                    unit=None,
                    fact_kind="directly_observed",
                    source=norm_v.source,
                    scope=norm_v.scope,
                    availability_status="partial",
                    ts=obs_ts,
                    limitations=gpu_limits,
                )
            )
            if norm_v.vendor is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"gpu.virtual.{idx}.vendor",
                        component="gpu",
                        attribute=f"virtual_adapter_{idx}_vendor",
                        value=norm_v.vendor,
                        unit=None,
                        fact_kind="directly_observed",
                        source=norm_v.source,
                        scope=norm_v.scope,
                        availability_status="partial",
                        ts=obs_ts,
                        limitations=gpu_limits,
                    )
                )
            if norm_v.driver is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"gpu.virtual.{idx}.driver",
                        component="gpu",
                        attribute=f"virtual_adapter_{idx}_driver",
                        value=norm_v.driver,
                        unit=None,
                        fact_kind="directly_observed",
                        source=norm_v.source,
                        scope=norm_v.scope,
                        availability_status="partial",
                        ts=obs_ts,
                        limitations=gpu_limits,
                    )
                )

        if gpu.dxg_interface_present:
            facts.append(
                _make_fact(
                    fact_id="gpu.dxg_interface_present",
                    component="gpu",
                    attribute="dxg_interface_present",
                    value=True,
                    unit=None,
                    fact_kind="directly_observed",
                    source="/dev/dxg",
                    scope="wsl_paravirtualized",
                    availability_status="partial",
                    ts=obs_ts,
                    limitations=("Paravirtualized GPU interface presence does not identify physical GPU model or VRAM.",),
                )
            )

        presence_note = (
            None
            if phys_list
            else "No physical GPU directly identified; an empty physical GPU list does not prove the computer has no GPU."
        )
        if not phys_list:
            facts.append(
                _make_fact(
                    fact_id="gpu.physical.unavailable",
                    component="gpu",
                    attribute="physical_gpu",
                    value=None,
                    unit=None,
                    fact_kind="unavailable" if gpu.unavailable_reason else "unknown",
                    source="+".join(gpu.sources) or "lspci",
                    scope=gpu.scope,
                    availability_status="unavailable",
                    ts=obs_ts,
                    limitations=(presence_note,) if presence_note else (),
                )
            )

        norm_gpu = NormalizedGpu(
            availability_status=gpu.status,
            physical_gpus=tuple(phys_list),
            virtual_or_paravirtual_adapters=tuple(virt_list),
            dxg_interface_present=gpu.dxg_interface_present,
            physical_gpu_presence_note=presence_note,
            scope=gpu.scope,
            sources=tuple(sanitize_hardware_string(s, max_len=64) or "unknown" for s in gpu.sources),
            unavailable_reason=sanitize_hardware_string(gpu.unavailable_reason),
            limitations=gpu_limits,
        )
    else:
        norm_gpu = NormalizedGpu(availability_status="not_inspected", scope="unknown")

    # 7. Motherboard
    if "motherboard" in active_set:
        mb = snapshot.motherboard
        mb_limits = _sanitize_notes(mb.notes)
        norm_mb = NormalizedMotherboard(
            availability_status=mb.status,
            manufacturer=sanitize_hardware_string(mb.manufacturer),
            model=sanitize_hardware_string(mb.model),
            version=sanitize_hardware_string(mb.version),
            system_vendor=sanitize_hardware_string(mb.system_vendor),
            system_product=sanitize_hardware_string(mb.system_product),
            scope=mb.scope,
            sources=tuple(sanitize_hardware_string(s, max_len=64) or "unknown" for s in mb.sources),
            unavailable_reason=sanitize_hardware_string(mb.unavailable_reason),
            limitations=mb_limits,
        )
        facts.extend(
            [
                _make_fact(
                    fact_id="motherboard.manufacturer",
                    component="motherboard",
                    attribute="manufacturer",
                    value=norm_mb.manufacturer,
                    unit=None,
                    fact_kind="directly_observed" if norm_mb.manufacturer else "unavailable",
                    source="+".join(norm_mb.sources) or "sysfs_dmi",
                    scope=mb.scope,
                    availability_status="available" if norm_mb.manufacturer else "unavailable",
                    ts=obs_ts,
                    limitations=((norm_mb.unavailable_reason,) if norm_mb.unavailable_reason else mb_limits),
                ),
                _make_fact(
                    fact_id="motherboard.model",
                    component="motherboard",
                    attribute="model",
                    value=norm_mb.model,
                    unit=None,
                    fact_kind="directly_observed" if norm_mb.model else "unavailable",
                    source="+".join(norm_mb.sources) or "sysfs_dmi",
                    scope=mb.scope,
                    availability_status=mb.status,
                    ts=obs_ts,
                    limitations=((norm_mb.unavailable_reason,) if norm_mb.unavailable_reason else mb_limits),
                ),
            ]
        )
        for mb_attr, mb_val in (
            ("version", norm_mb.version),
            ("system_vendor", norm_mb.system_vendor),
            ("system_product", norm_mb.system_product),
        ):
            if mb_val is not None:
                facts.append(
                    _make_fact(
                        fact_id=f"motherboard.{mb_attr}",
                        component="motherboard",
                        attribute=mb_attr,
                        value=mb_val,
                        unit=None,
                        fact_kind="directly_observed",
                        source="+".join(norm_mb.sources) or "sysfs_dmi",
                        scope=mb.scope,
                        availability_status="available",
                        ts=obs_ts,
                    )
                )
    else:
        norm_mb = NormalizedMotherboard(availability_status="not_inspected", scope="unknown")

    # 8. BIOS
    if "bios" in active_set:
        bios = snapshot.bios
        bios_limits = _sanitize_notes(bios.notes)
        norm_bios = NormalizedBios(
            availability_status=bios.status,
            vendor=sanitize_hardware_string(bios.vendor),
            version=sanitize_hardware_string(bios.version),
            release_date=sanitize_hardware_string(bios.release_date, max_len=64),
            scope=bios.scope,
            sources=tuple(sanitize_hardware_string(s, max_len=64) or "unknown" for s in bios.sources),
            unavailable_reason=sanitize_hardware_string(bios.unavailable_reason),
            limitations=bios_limits,
        )
        facts.extend(
            [
                _make_fact(
                    fact_id="bios.vendor",
                    component="bios",
                    attribute="vendor",
                    value=norm_bios.vendor,
                    unit=None,
                    fact_kind="directly_observed" if norm_bios.vendor else "unavailable",
                    source="+".join(norm_bios.sources) or "sysfs_dmi",
                    scope=bios.scope,
                    availability_status="available" if norm_bios.vendor else "unavailable",
                    ts=obs_ts,
                    limitations=((norm_bios.unavailable_reason,) if norm_bios.unavailable_reason else bios_limits),
                ),
                _make_fact(
                    fact_id="bios.version",
                    component="bios",
                    attribute="version",
                    value=norm_bios.version,
                    unit=None,
                    fact_kind="directly_observed" if norm_bios.version else "unavailable",
                    source="+".join(norm_bios.sources) or "sysfs_dmi",
                    scope=bios.scope,
                    availability_status="available" if norm_bios.version else "unavailable",
                    ts=obs_ts,
                    limitations=((norm_bios.unavailable_reason,) if norm_bios.unavailable_reason else bios_limits),
                ),
                _make_fact(
                    fact_id="bios.release_date",
                    component="bios",
                    attribute="release_date",
                    value=norm_bios.release_date,
                    unit=None,
                    fact_kind="directly_observed" if norm_bios.release_date else "unavailable",
                    source="+".join(norm_bios.sources) or "sysfs_dmi",
                    scope=bios.scope,
                    availability_status="available" if norm_bios.release_date else "unavailable",
                    ts=obs_ts,
                    limitations=((norm_bios.unavailable_reason,) if norm_bios.unavailable_reason else bios_limits),
                ),
            ]
        )
    else:
        norm_bios = NormalizedBios(availability_status="not_inspected", scope="unknown")

    # Add optional caller-supplied observations and detect equivalent-scope conflicts.
    if extra_observations:
        facts.extend(extra_observations)
    conflicts = detect_equivalent_conflicts(facts)
    if conflicts:
        facts.extend(conflicts)

    validated_facts = validate_evidence_graph(facts)

    report = NormalizedHardwareReport(
        observation_timestamp=obs_ts,
        inspected_components=active_tuple,
        environment=norm_env,
        cpu=norm_cpu,
        memory=norm_mem,
        memory_hardware=norm_mh,
        storage=norm_storage,
        gpu=norm_gpu,
        motherboard=norm_mb,
        bios=norm_bios,
        limitations=_sanitize_notes(snapshot.limitations),
    )
    return report, validated_facts
