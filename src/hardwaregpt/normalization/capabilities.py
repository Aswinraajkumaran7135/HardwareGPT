"""Deterministic hardware capability assessment for HardwareGPT Phase 4."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from hardwaregpt.models import HardwareScope
from hardwaregpt.normalization.evidence import (
    EvidenceAvailabilityStatus,
    EvidenceFact,
)
from hardwaregpt.normalization.normalizer import NormalizedHardwareReport


class CapabilityItem(BaseModel):
    """Availability and provenance summary for a single inspection capability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    capability_id: str
    label: str
    availability_status: EvidenceAvailabilityStatus
    supporting_fact_ids: tuple[str, ...] = ()
    scope: HardwareScope
    limitations: tuple[str, ...] = ()
    unavailable_reason: str | None = None


class CapabilitySummary(BaseModel):
    """Structured assessment of all 10 Phase 4 hardware capabilities."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    capabilities: tuple[CapabilityItem, ...] = Field(min_length=10, max_length=10)


def _filter_existing_facts(
    candidate_ids: Sequence[str],
    valid_fact_ids: set[str],
) -> tuple[str, ...]:
    return tuple(fid for fid in candidate_ids if fid in valid_fact_ids)


def assess_capabilities(
    report: NormalizedHardwareReport,
    evidence: Sequence[EvidenceFact],
) -> CapabilitySummary:
    """Assess all 10 hardware capabilities strictly from normalized data and evidence."""
    valid_ids = {fact.fact_id for fact in evidence}
    inspected = set(report.inspected_components)
    items: list[CapabilityItem] = []

    def _not_inspected(cap_id: str, label: str) -> CapabilityItem:
        return CapabilityItem(
            capability_id=cap_id,
            label=label,
            availability_status="not_inspected",
            supporting_fact_ids=(),
            scope="unknown",
            limitations=("Component was not requested in this selective inspection.",),
            unavailable_reason="Not inspected in this request.",
        )

    # 1. CPU inspection
    if "cpu" not in inspected or report.cpu.availability_status == "not_inspected":
        items.append(_not_inspected("cpu_inspection", "CPU inspection"))
    else:
        items.append(
            CapabilityItem(
                capability_id="cpu_inspection",
                label="CPU inspection",
                availability_status=report.cpu.availability_status,
                supporting_fact_ids=_filter_existing_facts(
                    ("cpu.model_name", "cpu.logical_cpus", "cpu.frequency_mhz"),
                    valid_ids,
                ),
                scope=report.cpu.scope,
                limitations=report.cpu.limitations,
            )
        )

    # 2. Guest memory inspection
    if "memory" not in inspected or report.memory.availability_status == "not_inspected":
        items.append(_not_inspected("guest_memory_inspection", "Guest memory inspection"))
    else:
        mem_limits = list(report.memory.limitations)
        if report.memory.is_virtual_guest_memory and not any("physical" in x.lower() for x in mem_limits):
            mem_limits.append("Measures guest VM memory allocation, not physical host RAM.")
        items.append(
            CapabilityItem(
                capability_id="guest_memory_inspection",
                label="Guest memory inspection",
                availability_status=report.memory.availability_status,
                supporting_fact_ids=_filter_existing_facts(
                    (
                        "memory.guest.total_bytes",
                        "memory.guest.total_gib",
                        "memory.guest.available_bytes",
                        "memory.guest.utilization_percent",
                    ),
                    valid_ids,
                ),
                scope=report.memory.scope,
                limitations=tuple(mem_limits),
            )
        )

    # 3. Physical RAM module inspection & 4. Maximum RAM capacity inspection
    if "memory_hardware" not in inspected or report.memory_hardware.availability_status == "not_inspected":
        items.append(
            _not_inspected("physical_ram_module_inspection", "Physical RAM module inspection")
        )
        items.append(
            _not_inspected("max_ram_capacity_inspection", "Maximum RAM capacity inspection")
        )
    else:
        mh = report.memory_hardware
        mod_facts = [f"memory_hardware.module.{i}.size_bytes" for i in range(len(mh.modules))]
        mod_facts.append("memory_hardware.slots_total")
        mod_status: EvidenceAvailabilityStatus = (
            "available" if mh.modules else mh.availability_status
        )
        items.append(
            CapabilityItem(
                capability_id="physical_ram_module_inspection",
                label="Physical RAM module inspection",
                availability_status=mod_status,
                supporting_fact_ids=_filter_existing_facts(mod_facts, valid_ids),
                scope=mh.scope,
                limitations=mh.limitations,
                unavailable_reason=mh.unavailable_reason if mod_status != "available" else None,
            )
        )

        max_cap_status: EvidenceAvailabilityStatus = (
            "available" if mh.max_capacity is not None else "unavailable"
        )
        items.append(
            CapabilityItem(
                capability_id="max_ram_capacity_inspection",
                label="Maximum RAM capacity inspection",
                availability_status=max_cap_status,
                supporting_fact_ids=_filter_existing_facts(
                    ("memory_hardware.max_capacity_bytes",),
                    valid_ids,
                ),
                scope=mh.scope,
                limitations=mh.limitations,
                unavailable_reason=mh.unavailable_reason if max_cap_status != "available" else None,
            )
        )

    # 5. Storage inspection
    if "storage" not in inspected or report.storage.availability_status == "not_inspected":
        items.append(_not_inspected("storage_inspection", "Storage inspection"))
    else:
        st = report.storage
        st_fact_ids = [f"storage.block.{i}.size_bytes" for i in range(len(st.block_devices))] + [
            f"storage.fs.{i}.size_bytes" for i in range(len(st.filesystems))
        ]
        items.append(
            CapabilityItem(
                capability_id="storage_inspection",
                label="Storage inspection",
                availability_status=st.availability_status,
                supporting_fact_ids=_filter_existing_facts(st_fact_ids, valid_ids),
                scope=st.scope,
                limitations=st.limitations,
            )
        )

    # 6. GPU detection, 7. Physical GPU identification, 8. GPU memory inspection
    if "gpu" not in inspected or report.gpu.availability_status == "not_inspected":
        items.append(_not_inspected("gpu_detection", "GPU detection"))
        items.append(_not_inspected("physical_gpu_identification", "Physical GPU identification"))
        items.append(_not_inspected("gpu_memory_inspection", "GPU memory inspection"))
    else:
        gpu = report.gpu
        det_fact_ids = (
            [f"gpu.physical.{i}.name" for i in range(len(gpu.physical_gpus))]
            + [f"gpu.virtual.{i}.name" for i in range(len(gpu.virtual_or_paravirtual_adapters))]
            + ["gpu.dxg_interface_present", "gpu.physical.unavailable"]
        )
        items.append(
            CapabilityItem(
                capability_id="gpu_detection",
                label="GPU detection",
                availability_status=gpu.availability_status,
                supporting_fact_ids=_filter_existing_facts(det_fact_ids, valid_ids),
                scope=gpu.scope,
                limitations=gpu.limitations,
                unavailable_reason=gpu.unavailable_reason if gpu.availability_status != "available" else None,
            )
        )

        phys_status: EvidenceAvailabilityStatus = (
            "available" if gpu.physical_gpus else "unavailable"
        )
        phys_fact_ids = [f"gpu.physical.{i}.name" for i in range(len(gpu.physical_gpus))] + [
            "gpu.physical.unavailable"
        ]
        items.append(
            CapabilityItem(
                capability_id="physical_gpu_identification",
                label="Physical GPU identification",
                availability_status=phys_status,
                supporting_fact_ids=_filter_existing_facts(phys_fact_ids, valid_ids),
                scope=gpu.scope,
                limitations=gpu.limitations,
                unavailable_reason=(
                    gpu.unavailable_reason or gpu.physical_gpu_presence_note
                    if phys_status != "available"
                    else None
                ),
            )
        )

        has_vram = any(g.vram_size is not None for g in gpu.physical_gpus)
        vram_status: EvidenceAvailabilityStatus = "available" if has_vram else "unavailable"
        vram_fact_ids = []
        for i, g in enumerate(gpu.physical_gpus):
            if g.vram_size is not None:
                vram_fact_ids.extend(
                    [f"gpu.physical.{i}.vram_mib", f"gpu.physical.{i}.vram_gib"]
                )
        items.append(
            CapabilityItem(
                capability_id="gpu_memory_inspection",
                label="GPU memory inspection",
                availability_status=vram_status,
                supporting_fact_ids=_filter_existing_facts(vram_fact_ids, valid_ids),
                scope=gpu.scope,
                limitations=gpu.limitations,
                unavailable_reason=(
                    "Physical GPU VRAM is not exposed by current drivers/interfaces."
                    if vram_status != "available"
                    else None
                ),
            )
        )

    # 9. Motherboard identification
    if "motherboard" not in inspected or report.motherboard.availability_status == "not_inspected":
        items.append(_not_inspected("motherboard_identification", "Motherboard identification"))
    else:
        mb = report.motherboard
        items.append(
            CapabilityItem(
                capability_id="motherboard_identification",
                label="Motherboard identification",
                availability_status=mb.availability_status,
                supporting_fact_ids=_filter_existing_facts(("motherboard.model",), valid_ids),
                scope=mb.scope,
                limitations=mb.limitations,
                unavailable_reason=mb.unavailable_reason,
            )
        )

    # 10. BIOS inspection
    if "bios" not in inspected or report.bios.availability_status == "not_inspected":
        items.append(_not_inspected("bios_inspection", "BIOS inspection"))
    else:
        bios = report.bios
        items.append(
            CapabilityItem(
                capability_id="bios_inspection",
                label="BIOS inspection",
                availability_status=bios.availability_status,
                supporting_fact_ids=_filter_existing_facts(("bios.vendor",), valid_ids),
                scope=bios.scope,
                limitations=bios.limitations,
                unavailable_reason=bios.unavailable_reason,
            )
        )

    return CapabilitySummary(capabilities=tuple(items))
