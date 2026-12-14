"""Hardware dashboard pages (Pages 2–8) rendering normalized, privacy-filtered telemetry."""

from __future__ import annotations

from typing import Any

from hardwaregpt.normalization.evidence import EvidenceAvailabilityStatus
from hardwaregpt.ui.components import (
    render_evidence_and_capabilities_panel,
    render_freshness_bar,
    render_kv_cards,
    render_page_header,
    render_scope_and_limitations,
)
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.evidence import (
    format_byte_size_pair,
    format_optional_int,
    format_optional_text,
    summarize_gpu_presence,
)
from hardwaregpt.ui.services import DashboardObservationBundle, HardwareGPTService
from hardwaregpt.ui.session_state import get_dashboard_snapshot_for_section
from hardwaregpt.ui.theme import format_status_indicator, render_safe_plain_block, sanitize_ui_text


def _get_bundle_with_action(
    st_module: Any,
    *,
    section_key: str,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
    button_label: str,
) -> DashboardObservationBundle | None:
    existing = get_dashboard_snapshot_for_section(session_state, section_key)
    return render_freshness_bar(
        st_module,
        section_key=section_key,
        bundle=existing,
        service=service,
        session_state=session_state,
        config=config,
        button_label=button_label,
    )


def render_system_overview_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="System Overview",
        subtitle="Full read-only snapshot across environment, CPU, memory, storage, GPU, motherboard, and BIOS.",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="overview",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect Full System",
    )
    if bundle is None:
        return

    report = bundle.report
    gpu_headline, gpu_detail = summarize_gpu_presence(report.gpu)

    render_scope_and_limitations(
        st_module,
        availability_status=report.environment.availability_status,
        scope=report.environment.scope,
        limitations=report.limitations,
    )

    cards = [
        ("Environment Scope", format_optional_text(report.environment.scope)),
        ("Architecture / Kernel", f"{format_optional_text(report.environment.architecture)} / {format_optional_text(report.environment.kernel_release)}"),
        ("Processor", format_optional_text(report.cpu.model_name)),
        ("Logical CPUs Exposed", format_optional_int(report.cpu.logical_cpus)),
        ("Guest RAM Total", format_byte_size_pair(report.memory.total)),
        ("Guest RAM Available", format_byte_size_pair(report.memory.available)),
        ("Physical GPU Status", gpu_headline),
        ("Motherboard / BIOS", f"{report.motherboard.availability_status} / {report.bios.availability_status}"),
    ]
    render_kv_cards(st_module, cards, columns=2)
    render_safe_plain_block(st_module, f"GPU Note: {gpu_detail}", max_len=512)

    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=None,
        capability_names=None,
    )


def render_processor_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="Processor",
        subtitle="CPU model, architecture, exposed logical topology, and cache metadata via approved get_cpu_info.",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="cpu",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect Processor",
    )
    if bundle is None:
        return

    cpu = bundle.report.cpu
    render_scope_and_limitations(
        st_module,
        availability_status=cpu.availability_status,
        scope=cpu.scope,
        limitations=cpu.limitations,
    )
    freq_label = (
        f"{cpu.reported_frequency.mhz:.1f} MHz ({cpu.reported_frequency.ghz:.2f} GHz)"
        if cpu.reported_frequency is not None and cpu.reported_frequency.mhz is not None
        else "Unavailable / Not reported"
    )
    cards = [
        ("Processor Model", format_optional_text(cpu.model_name)),
        ("Vendor / Architecture", f"{format_optional_text(cpu.vendor_id)} / {format_optional_text(cpu.architecture)}"),
        ("Logical CPUs Exposed", format_optional_int(cpu.logical_cpus)),
        ("Cores per Socket / Threads per Core", f"{format_optional_int(cpu.cores_per_socket)} / {format_optional_int(cpu.threads_per_core)}"),
        ("Reported Frequency", freq_label),
        ("Hypervisor / Virtualization", f"{format_optional_text(cpu.hypervisor_vendor)} / {format_optional_text(cpu.virtualization)}"),
        ("Caches (L1d / L2 / L3)", f"{format_optional_text(cpu.l1d_cache)} / {format_optional_text(cpu.l2_cache)} / {format_optional_text(cpu.l3_cache)}"),
        ("Sockets", format_optional_int(cpu.sockets)),
    ]
    render_kv_cards(st_module, cards, columns=2)
    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=("cpu",),
        capability_names=("cpu_inspection",),
    )


def render_memory_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="Memory",
        subtitle="Guest kernel RAM/swap telemetry and physical DIMM slot inspection (distinct scopes).",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="memory",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect Memory",
    )
    if bundle is None:
        return

    mem = bundle.report.memory
    mem_hw = bundle.report.memory_hardware

    st_module.subheader("1. Kernel / Guest RAM Allocation")
    render_scope_and_limitations(
        st_module,
        availability_status=mem.availability_status,
        scope=mem.scope,
        limitations=mem.limitations,
    )
    ram_pct = (
        f"{mem.ram_utilization.percent:.1f}% ({'verified' if mem.ram_utilization.is_consistent else mem.ram_utilization.inconsistency_note or 'inconsistent'})"
        if mem.ram_utilization is not None and mem.ram_utilization.percent is not None
        else "Unavailable"
    )
    swap_pct = (
        f"{mem.swap_utilization.percent:.1f}% ({'verified' if mem.swap_utilization.is_consistent else mem.swap_utilization.inconsistency_note or 'inconsistent'})"
        if mem.swap_utilization is not None and mem.swap_utilization.percent is not None
        else "Unavailable"
    )
    render_kv_cards(
        st_module,
        [
            ("Guest Total RAM", format_byte_size_pair(mem.total)),
            ("Guest Available RAM", format_byte_size_pair(mem.available)),
            ("Guest Used RAM", format_byte_size_pair(mem.used)),
            ("RAM Utilization", ram_pct),
            ("Swap Total / Free", f"{format_byte_size_pair(mem.swap_total)} | Free: {format_byte_size_pair(mem.swap_free)}"),
            ("Swap Utilization", swap_pct),
        ],
        columns=2,
    )

    st_module.subheader("2. Physical RAM Slots & Hardware Capacity")
    render_scope_and_limitations(
        st_module,
        availability_status=mem_hw.availability_status,
        scope=mem_hw.scope,
        limitations=mem_hw.limitations,
        unavailable_reason=mem_hw.unavailable_reason,
    )
    render_kv_cards(
        st_module,
        [
            ("Total Physical Slots", format_optional_int(mem_hw.slots_total)),
            ("Populated Slots", format_optional_int(mem_hw.slots_populated)),
            ("Maximum Supported Capacity", format_byte_size_pair(mem_hw.max_capacity)),
            ("Observed Physical DIMM Records", str(len(mem_hw.modules)) if mem_hw.modules else "Unavailable / None observed"),
        ],
        columns=2,
    )
    if mem_hw.modules:
        mod_rows = [
            {
                "Slot": format_optional_text(m.slot),
                "Type": format_optional_text(m.memory_type),
                "Size": format_byte_size_pair(m.size),
                "Speed": f"{m.transfer_rate.mts} MT/s" if m.transfer_rate and m.transfer_rate.mts else "Unavailable",
                "Manufacturer": format_optional_text(m.manufacturer),
            }
            for m in mem_hw.modules
        ]
        st_module.dataframe(mod_rows, width="stretch", hide_index=True)

    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=("memory", "memory_hardware"),
        capability_names=("guest_memory_inspection", "physical_ram_module_inspection", "max_ram_capacity_inspection"),
    )


def render_storage_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="Storage",
        subtitle="Block devices and mounted filesystems distinguishing WSL virtual disks from host/other mounts.",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="storage",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect Storage",
    )
    if bundle is None:
        return

    storage = bundle.report.storage
    render_scope_and_limitations(
        st_module,
        availability_status=storage.availability_status,
        scope=storage.scope,
        limitations=storage.limitations,
    )

    st_module.subheader(f"Block Devices ({len(storage.block_devices)})")
    if not storage.block_devices:
        st_module.info("No block devices reported.")
    else:
        blk_rows = [
            {
                "Name": sanitize_ui_text(b.name, max_len=64),
                "Type": sanitize_ui_text(b.device_type, max_len=32),
                "Virtual Disk": "Yes" if b.is_virtual_disk else "No / Unverified",
                "Size": format_byte_size_pair(b.size),
                "Model": format_optional_text(b.model),
                "Mountpoint": format_optional_text(b.mountpoint, fallback="-"),
            }
            for b in storage.block_devices
        ]
        st_module.dataframe(blk_rows, width="stretch", hide_index=True)

    st_module.subheader(f"Mounted Filesystems ({len(storage.filesystems)})")
    if not storage.filesystems:
        st_module.info("No mounted filesystems reported.")
    else:
        fs_rows = [
            {
                "Mount Target": sanitize_ui_text(fs.target, max_len=128),
                "Classification": sanitize_ui_text(fs.classification, max_len=64),
                "Size": format_byte_size_pair(fs.size),
                "Available": format_byte_size_pair(fs.available),
                "Utilization": f"{fs.utilization.percent:.1f}%" if fs.utilization.percent is not None else "Unavailable",
            }
            for fs in storage.filesystems
        ]
        st_module.dataframe(fs_rows, width="stretch", hide_index=True)

    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=("storage",),
        capability_names=("storage_inspection",),
    )


def render_graphics_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="Graphics",
        subtitle="GPU and paravirtualized display inspection without inferring physical GPUs from /dev/dxg alone.",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="gpu",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect Graphics",
    )
    if bundle is None:
        return

    gpu = bundle.report.gpu
    gpu_headline, gpu_detail = summarize_gpu_presence(gpu)

    render_scope_and_limitations(
        st_module,
        availability_status=gpu.availability_status,
        scope=gpu.scope,
        limitations=gpu.limitations,
        unavailable_reason=gpu.unavailable_reason,
    )

    render_kv_cards(
        st_module,
        [
            ("Physical GPU Verification", gpu_headline),
            ("Physical GPU Count", f"{len(gpu.physical_gpus)} verified" if gpu.physical_gpus else "Unknown / Unavailable"),
            ("WSL /dev/dxg Interface", "Present (GPU paravirtualization interface)" if gpu.dxg_interface_present else "Not detected"),
            ("Virtual / Paravirtual Adapters", str(len(gpu.virtual_or_paravirtual_adapters)) if gpu.virtual_or_paravirtual_adapters else "None detected"),
        ],
        columns=2,
    )
    render_safe_plain_block(st_module, gpu_detail, max_len=512)

    if gpu.physical_gpus:
        st_module.subheader("Verified Physical GPUs")
        st_module.dataframe(
            [
                {
                    "Name": sanitize_ui_text(g.name, max_len=128),
                    "Vendor": format_optional_text(g.vendor),
                    "Driver": format_optional_text(g.driver),
                    "VRAM": f"{g.reported_vram_mib} MiB" if g.reported_vram_mib else "Unavailable",
                    "Source": sanitize_ui_text(g.source, max_len=64),
                }
                for g in gpu.physical_gpus
            ],
            width="stretch",
            hide_index=True,
        )

    if gpu.virtual_or_paravirtual_adapters:
        st_module.subheader("Virtual / Paravirtual Display Adapters")
        st_module.dataframe(
            [
                {
                    "Name": sanitize_ui_text(g.name, max_len=128),
                    "Kind": sanitize_ui_text(g.adapter_kind, max_len=48),
                    "Driver": format_optional_text(g.driver),
                    "Scope": sanitize_ui_text(g.scope, max_len=48),
                    "Source": sanitize_ui_text(g.source, max_len=64),
                }
                for g in gpu.virtual_or_paravirtual_adapters
            ],
            width="stretch",
            hide_index=True,
        )

    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=("gpu",),
        capability_names=("gpu_detection", "physical_gpu_identification", "gpu_memory_inspection"),
    )


def render_motherboard_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="Motherboard",
        subtitle="Motherboard vendor and board model metadata (serial numbers and UUIDs are strictly excluded).",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="motherboard",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect Motherboard",
    )
    if bundle is None:
        return

    mb = bundle.report.motherboard
    render_scope_and_limitations(
        st_module,
        availability_status=mb.availability_status,
        scope=mb.scope,
        limitations=mb.limitations,
        unavailable_reason=mb.unavailable_reason,
    )
    render_kv_cards(
        st_module,
        [
            ("Manufacturer", format_optional_text(mb.manufacturer)),
            ("Model", format_optional_text(mb.model)),
            ("Board Version", format_optional_text(mb.version)),
            ("System Vendor / Product", f"{format_optional_text(mb.system_vendor)} / {format_optional_text(mb.system_product)}"),
        ],
        columns=2,
    )
    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=("motherboard",),
        capability_names=("motherboard_identification",),
    )


def render_bios_page(
    st_module: Any,
    *,
    service: HardwareGPTService,
    session_state: Any,
    config: UIConfig,
) -> None:
    render_page_header(
        st_module,
        title="BIOS and Firmware",
        subtitle="BIOS/UEFI vendor, firmware version, and release date without assuming absence when unavailable in WSL.",
    )
    bundle = _get_bundle_with_action(
        st_module,
        section_key="bios",
        service=service,
        session_state=session_state,
        config=config,
        button_label="Inspect BIOS",
    )
    if bundle is None:
        return

    bios = bundle.report.bios
    render_scope_and_limitations(
        st_module,
        availability_status=bios.availability_status,
        scope=bios.scope,
        limitations=bios.limitations,
        unavailable_reason=bios.unavailable_reason,
    )
    render_kv_cards(
        st_module,
        [
            ("BIOS / UEFI Vendor", format_optional_text(bios.vendor)),
            ("Firmware Version", format_optional_text(bios.version)),
            ("Release Date", format_optional_text(bios.release_date)),
            ("Verification Sources", ", ".join(bios.sources) if bios.sources else "Unavailable"),
        ],
        columns=2,
    )
    render_evidence_and_capabilities_panel(
        st_module,
        evidence=bundle.evidence,
        capabilities=bundle.capabilities,
        components=("bios",),
        capability_names=("bios_inspection",),
    )
