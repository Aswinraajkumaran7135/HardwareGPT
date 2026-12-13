"""Tests for Phase 4 deterministic capability assessment and summary generation."""

from __future__ import annotations

from datetime import datetime, timezone

from hardwaregpt.inspectors.system import collect_hardware_snapshot
from hardwaregpt.models import (
    BiosInfo,
    CpuInfo,
    EnvironmentInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.normalization.summary import generate_deterministic_summary


def test_selective_inspection_marks_unrequested_capabilities_not_inspected() -> None:
    snap = HardwareSnapshot(
        collected_at_utc=datetime(2026, 12, 13, 17, 0, 0, tzinfo=timezone.utc),
        environment=EnvironmentInfo(
            hostname="unknown",
            kernel_release="unknown",
            kernel_version="unknown",
            architecture="unknown",
            is_wsl=False,
            scope="unknown",
            scope_note="Not inspected",
        ),
        cpu=CpuInfo(
            architecture="x86_64",
            model_name="Test CPU",
            logical_cpus=4,
            scope="native_linux_host",
        ),
        memory=MemoryInfo(
            total_bytes=0,
            used_bytes=0,
            free_bytes=0,
            shared_bytes=0,
            buffers_cached_bytes=0,
            available_bytes=0,
            swap_total_bytes=0,
            swap_used_bytes=0,
            swap_free_bytes=0,
            scope="unknown",
        ),
        storage=StorageInfo(scope="unknown"),
    )

    report, evidence = normalize_hardware_snapshot(snap, inspected_components=("cpu",))
    caps = assess_capabilities(report, evidence)
    by_cap = {c.capability_id: c for c in caps.capabilities}

    assert len(caps.capabilities) == 10
    assert by_cap["cpu_inspection"].availability_status == "available"
    assert by_cap["cpu_inspection"].supporting_fact_ids

    # Uninspected components MUST be not_inspected, never unavailable!
    for other_id in (
        "guest_memory_inspection",
        "physical_ram_module_inspection",
        "max_ram_capacity_inspection",
        "storage_inspection",
        "gpu_detection",
        "physical_gpu_identification",
        "gpu_memory_inspection",
        "motherboard_identification",
        "bios_inspection",
    ):
        assert by_cap[other_id].availability_status == "not_inspected"
        assert by_cap[other_id].supporting_fact_ids == ()


def test_deterministic_summary_identical_for_identical_input_and_live_wsl2() -> None:
    snapshot = collect_hardware_snapshot()
    report_a, evidence_a = normalize_hardware_snapshot(snapshot)
    caps_a = assess_capabilities(report_a, evidence_a)
    summary_1 = generate_deterministic_summary(report_a, caps_a)
    summary_2 = generate_deterministic_summary(report_a, caps_a)

    assert summary_1 == summary_2
    assert "WSL2" in summary_1 or "wsl_virtual_guest" in summary_1
    assert "Capability Assessment:" in summary_1
    # No speculative upgrade advice
    assert "recommend upgrading" not in summary_1.lower()

    # All capability supporting_fact_ids must exist in evidence.
    valid_ids = {f.fact_id for f in evidence_a}
    for cap in caps_a.capabilities:
        assert all(fid in valid_ids for fid in cap.supporting_fact_ids)
