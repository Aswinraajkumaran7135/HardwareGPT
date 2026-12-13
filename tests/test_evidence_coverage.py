"""Evidence coverage and provenance tests across all 8 hardware categories (Phase 6)."""

from __future__ import annotations

from datetime import datetime, timezone

from hardwaregpt.models import (
    AdvancedMemoryInfo,
    BiosInfo,
    BlockDeviceInfo,
    CpuInfo,
    EnvironmentInfo,
    FilesystemMountInfo,
    GpuDeviceInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    MemoryModuleInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.evidence import validate_evidence_graph
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot


def _full_native_snapshot() -> HardwareSnapshot:
    return HardwareSnapshot(
        collected_at_utc=datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc),
        environment=EnvironmentInfo(
            hostname="workstation-01",
            kernel_release="6.8.0-generic",
            kernel_version="#1 SMP",
            architecture="x86_64",
            is_wsl=False,
            wsl_version=None,
            hypervisor_vendor="KVM",
            virtualization_type="kvm",
            scope="native_linux_host",
            scope_note="Native Linux host.",
        ),
        cpu=CpuInfo(
            architecture="x86_64",
            model_name="Intel Core i7-10810U",
            vendor_id="GenuineIntel",
            logical_cpus=12,
            cores_per_socket=6,
            threads_per_core=2,
            sockets=1,
            virtualization="VT-x",
            hypervisor_vendor=None,
            l1d_cache="192 KiB",
            l1i_cache="192 KiB",
            l2_cache="1.5 MiB",
            l3_cache="12 MiB",
            scope="native_linux_host",
        ),
        memory=MemoryInfo(
            total_bytes=16 * 1024**3,
            used_bytes=4 * 1024**3,
            free_bytes=10 * 1024**3,
            shared_bytes=128 * 1024**2,
            buffers_cached_bytes=2 * 1024**3,
            available_bytes=12 * 1024**3,
            swap_total_bytes=2 * 1024**3,
            swap_used_bytes=256 * 1024**2,
            swap_free_bytes=1792 * 1024**2,
            scope="native_linux_host",
        ),
        memory_hardware=AdvancedMemoryInfo(
            status="available",
            slots_total=2,
            slots_populated=2,
            max_capacity_bytes=64 * 1024**3,
            modules=[
                MemoryModuleInfo(
                    slot="DIMM A",
                    size_bytes=8 * 1024**3,
                    memory_type="DDR4",
                    speed_mts=3200,
                    configured_speed_mts=2667,
                    form_factor="SODIMM",
                    manufacturer="Micron",
                    populated=True,
                ),
            ],
            scope="native_linux_host",
            sources=["dmidecode"],
        ),
        storage=StorageInfo(
            block_devices=[
                BlockDeviceInfo(
                    name="nvme0n1",
                    size_bytes=500 * 1000**3,
                    device_type="disk",
                    mountpoint=None,
                    model="NVMe SSD 500GB",
                    transport="nvme",
                    is_virtual_disk=False,
                ),
            ],
            filesystems=[
                FilesystemMountInfo(
                    source="/dev/nvme0n1p1",
                    target="/",
                    size_bytes=480 * 1024**3,
                    used_bytes=120 * 1024**3,
                    available_bytes=360 * 1024**3,
                    capacity_percent="25%",
                    classification="linux_filesystem",
                ),
            ],
            scope="native_linux_host",
        ),
        gpu=GpuInfo(
            status="available",
            physical_gpus=[
                GpuDeviceInfo(
                    name="NVIDIA GeForce RTX 3060",
                    vendor="NVIDIA",
                    driver="nvidia",
                    driver_version="550.54",
                    vram_total_mb=12288,
                    adapter_kind="physical_gpu",
                    is_virtual_or_paravirtual=False,
                    scope="native_linux_host",
                    source="nvidia-smi",
                ),
            ],
            virtual_or_paravirtual_adapters=[
                GpuDeviceInfo(
                    name="Microsoft Basic Render Driver",
                    vendor="Microsoft",
                    driver="dxgkrnl",
                    adapter_kind="wsl_paravirtualized_adapter",
                    is_virtual_or_paravirtual=True,
                    scope="wsl_paravirtualized",
                    source="/dev/dxg",
                ),
            ],
            dxg_interface_present=True,
            scope="native_linux_host",
            sources=["nvidia-smi"],
        ),
        motherboard=MotherboardInfo(
            status="available",
            manufacturer="Dell Inc.",
            model="0XYZ12",
            version="A01",
            system_vendor="Dell Inc.",
            system_product="Latitude 7410",
            scope="native_linux_host",
            sources=["sysfs_dmi"],
        ),
        bios=BiosInfo(
            status="available",
            vendor="Dell Inc.",
            version="1.28.0",
            release_date="06/12/2025",
            scope="native_linux_host",
            sources=["sysfs_dmi"],
        ),
    )


def test_evidence_coverage_across_all_eight_hardware_categories() -> None:
    snap = _full_native_snapshot()
    report, evidence = normalize_hardware_snapshot(snap, cpu_reported_frequency="2300 MHz")

    validate_evidence_graph(evidence)
    fact_map = {fact.fact_id: fact for fact in evidence}
    assert len(fact_map) == len(evidence)

    expected_fact_ids = {
        # Environment
        "environment.is_wsl",
        "environment.scope",
        "environment.hostname",
        "environment.kernel_release",
        "environment.hypervisor_vendor",
        # CPU
        "cpu.model_name",
        "cpu.architecture",
        "cpu.vendor_id",
        "cpu.logical_cpus",
        "cpu.cores_per_socket",
        "cpu.threads_per_core",
        "cpu.sockets",
        "cpu.l1d_cache",
        "cpu.l1i_cache",
        "cpu.l2_cache",
        "cpu.l3_cache",
        "cpu.frequency_mhz",
        # Memory
        "memory.guest.total_bytes",
        "memory.guest.total_gib",
        "memory.guest.available_bytes",
        "memory.guest.available_gib",
        "memory.guest.used_bytes",
        "memory.guest.buffers_cached_bytes",
        "memory.guest.swap_total_bytes",
        "memory.guest.swap_total_gib",
        "memory.guest.swap_used_bytes",
        "memory.guest.utilization_percent",
        # Physical RAM hardware
        "memory_hardware.slots_total",
        "memory_hardware.slots_populated",
        "memory_hardware.max_capacity_bytes",
        "memory_hardware.max_capacity_gib",
        "memory_hardware.module.0.size_bytes",
        "memory_hardware.module.0.size_gib",
        "memory_hardware.module.0.memory_type",
        "memory_hardware.module.0.transfer_rate_mts",
        "memory_hardware.module.0.manufacturer",
        # Storage
        "storage.block.0.size_bytes",
        "storage.block.0.size_gib",
        "storage.block.0.is_virtual_disk",
        "storage.fs.0.size_bytes",
        "storage.fs.0.size_gib",
        "storage.fs.0.used_bytes",
        "storage.fs.0.available_bytes",
        "storage.fs.0.available_gib",
        "storage.fs.0.classification",
        "storage.fs.0.utilization_percent",
        # GPU
        "gpu.dxg_interface_present",
        "gpu.physical.0.name",
        "gpu.physical.0.vendor",
        "gpu.physical.0.driver",
        "gpu.physical.0.driver_version",
        "gpu.physical.0.vram_mib",
        "gpu.physical.0.vram_gib",
        "gpu.virtual.0.name",
        "gpu.virtual.0.vendor",
        "gpu.virtual.0.driver",
        # Motherboard
        "motherboard.manufacturer",
        "motherboard.model",
        "motherboard.version",
        "motherboard.system_vendor",
        "motherboard.system_product",
        # BIOS
        "bios.vendor",
        "bios.version",
        "bios.release_date",
    }
    missing = expected_fact_ids - set(fact_map.keys())
    assert not missing, f"Missing expected EvidenceFact IDs: {sorted(missing)}"

    # Verify derived facts cite existing observed sources
    assert fact_map["memory.guest.total_gib"].derived_from == ("memory.guest.total_bytes",)
    assert fact_map["memory.guest.utilization_percent"].derived_from == (
        "memory.guest.used_bytes",
        "memory.guest.total_bytes",
    )
    assert fact_map["memory_hardware.module.0.size_gib"].derived_from == (
        "memory_hardware.module.0.size_bytes",
    )
    assert fact_map["storage.fs.0.utilization_percent"].derived_from == (
        "storage.fs.0.used_bytes",
        "storage.fs.0.size_bytes",
    )
    assert fact_map["gpu.physical.0.vram_gib"].derived_from == ("gpu.physical.0.vram_mib",)
    assert report.gpu.physical_gpus[0].reported_vram_mib == 12288

    # Capabilities validate cleanly against expanded facts
    caps = assess_capabilities(report, evidence)
    assert len(caps.capabilities) == 10
    for item in caps.capabilities:
        for fid in item.supporting_fact_ids:
            assert fid in fact_map


def test_unobserved_and_not_inspected_fields_do_not_fabricate_evidence() -> None:
    snap = _full_native_snapshot()
    # Selectively inspect only cpu; memory/storage/gpu/motherboard/bios should not fabricate facts
    report, evidence = normalize_hardware_snapshot(snap, inspected_components=("cpu",))
    validate_evidence_graph(evidence)
    components_present = {fact.component for fact in evidence}
    assert components_present == {"cpu"}
    assert report.memory.availability_status == "not_inspected"
    assert report.storage.availability_status == "not_inspected"
    assert report.gpu.availability_status == "not_inspected"
    assert report.motherboard.availability_status == "not_inspected"
    assert report.bios.availability_status == "not_inspected"
