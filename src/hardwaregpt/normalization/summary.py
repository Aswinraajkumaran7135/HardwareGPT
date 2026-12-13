"""Deterministic, non-LLM human-readable hardware summary generator."""

from __future__ import annotations

from hardwaregpt.normalization.capabilities import CapabilitySummary
from hardwaregpt.normalization.normalizer import NormalizedHardwareReport


def generate_deterministic_summary(
    report: NormalizedHardwareReport,
    capabilities: CapabilitySummary,
) -> str:
    """Generate a deterministic, verified-facts-only human-readable hardware summary."""
    lines: list[str] = [
        "HardwareGPT Deterministic Hardware Summary",
        "=" * 56,
        f"Observation Timestamp (UTC): {report.observation_timestamp.isoformat()}",
        f"Inspected Components:        {', '.join(report.inspected_components)}",
    ]

    env = report.environment
    if env.availability_status != "not_inspected":
        lines.extend(
            [
                "",
                "Environment & Scope:",
                f"  - Scope: {env.scope} (WSL={env.is_wsl}, Hypervisor={env.hypervisor_vendor or 'None'})",
                f"  - Host/Arch/Kernel: {env.hostname or 'Unknown'} / {env.architecture or 'Unknown'} / {env.kernel_release or 'Unknown'}",
            ]
        )
        if env.scope_note:
            lines.append(f"  - Note: {env.scope_note}")

    cpu = report.cpu
    if cpu.availability_status != "not_inspected":
        freq_text = (
            f"{cpu.reported_frequency.mhz:.2f} MHz"
            if cpu.reported_frequency is not None
            else "Not reported"
        )
        lines.extend(
            [
                "",
                f"CPU ({cpu.scope}, status={cpu.availability_status}):",
                f"  - Processor: {cpu.model_name or 'Unknown'} ({cpu.architecture or 'Unknown'})",
                f"  - Visible Topology: {cpu.logical_cpus if cpu.logical_cpus is not None else 'Unknown'} logical CPUs, "
                f"{cpu.cores_per_socket if cpu.cores_per_socket is not None else 'Unknown'} cores/socket, "
                f"{cpu.threads_per_core if cpu.threads_per_core is not None else 'Unknown'} threads/core",
                f"  - Reported Frequency: {freq_text}",
            ]
        )

    mem = report.memory
    if mem.availability_status != "not_inspected" and mem.total is not None:
        mem_kind = "VM/Guest RAM" if mem.is_virtual_guest_memory else "OS-Visible RAM"
        util_str = (
            f"{mem.ram_utilization.percent:.2f}%"
            if mem.ram_utilization and mem.ram_utilization.percent is not None
            else "Unavailable"
        )
        lines.extend(
            [
                "",
                f"Memory ({mem_kind}, scope={mem.scope}):",
                f"  - Total: {mem.total.preferred_binary_display} / {mem.total.preferred_decimal_display} ({mem.total.raw_bytes:,} B)",
                f"  - Available: {mem.available.preferred_binary_display if mem.available else 'Unknown'} (Used: {util_str})",
                f"  - Swap Total: {mem.swap_total.preferred_binary_display if mem.swap_total else 'Unknown'}",
            ]
        )

    mh = report.memory_hardware
    if mh.availability_status != "not_inspected":
        lines.extend(
            [
                "",
                f"Physical RAM Hardware (scope={mh.scope}, status={mh.availability_status}):",
            ]
        )
        if mh.availability_status == "unavailable":
            lines.append(f"  - Unavailable: {mh.unavailable_reason or 'Not exposed'}")
        else:
            max_str = (
                f"{mh.max_capacity.preferred_binary_display} ({mh.max_capacity.raw_bytes:,} B)"
                if mh.max_capacity is not None
                else "Unavailable"
            )
            lines.append(
                f"  - Slots: {mh.slots_populated if mh.slots_populated is not None else 'Unknown'} / "
                f"{mh.slots_total if mh.slots_total is not None else 'Unknown'}, Max Capacity: {max_str}"
            )

    st = report.storage
    if st.availability_status != "not_inspected":
        lines.extend(
            [
                "",
                f"Storage (scope={st.scope}, status={st.availability_status}):",
                f"  - Block Devices: {len(st.block_devices)} shown (virtual={sum(1 for d in st.block_devices if d.is_virtual_disk)})",
            ]
        )
        for fs in st.filesystems:
            if fs.classification != "virtual_or_wsl_runtime":
                lines.append(
                    f"  - Mount {fs.target} [{fs.classification}]: "
                    f"{fs.size.preferred_binary_display} / {fs.size.preferred_decimal_display} "
                    f"(avail {fs.available.preferred_binary_display})"
                )

    gpu = report.gpu
    if gpu.availability_status != "not_inspected":
        lines.extend(
            [
                "",
                f"GPU & Display (scope={gpu.scope}, status={gpu.availability_status}):",
                f"  - /dev/dxg Interface: {gpu.dxg_interface_present}",
            ]
        )
        if gpu.physical_gpus:
            for g in gpu.physical_gpus:
                vram = (
                    f"{g.vram_size.preferred_binary_display} ({g.reported_vram_mib} MiB)"
                    if g.vram_size is not None
                    else "VRAM Unavailable"
                )
                lines.append(f"  - Physical GPU: {g.name} ({g.vendor or 'Unknown'}, {vram})")
        else:
            lines.append(f"  - Physical GPU: {gpu.physical_gpu_presence_note or 'Unavailable'}")
        for v in gpu.virtual_or_paravirtual_adapters:
            lines.append(f"  - Virtual/Paravirtual Adapter: {v.name} ({v.adapter_kind}, driver={v.driver or 'Unknown'})")

    mb = report.motherboard
    if mb.availability_status != "not_inspected":
        lines.extend(
            [
                "",
                f"Motherboard (scope={mb.scope}, status={mb.availability_status}):",
                f"  - Board: {mb.manufacturer or 'Unavailable'} / {mb.model or 'Unavailable'}",
            ]
        )
        if mb.unavailable_reason:
            lines.append(f"  - Reason: {mb.unavailable_reason}")

    bios = report.bios
    if bios.availability_status != "not_inspected":
        lines.extend(
            [
                "",
                f"BIOS / Firmware (scope={bios.scope}, status={bios.availability_status}):",
                f"  - Firmware: {bios.vendor or 'Unavailable'} / {bios.version or 'Unavailable'} (Date: {bios.release_date or 'Unavailable'})",
            ]
        )
        if bios.unavailable_reason:
            lines.append(f"  - Reason: {bios.unavailable_reason}")

    lines.extend(["", "Capability Assessment:"])
    for cap in capabilities.capabilities:
        reason = f" — {cap.unavailable_reason}" if cap.unavailable_reason else ""
        lines.append(f"  - {cap.label}: {cap.availability_status} (scope={cap.scope}){reason}")

    if report.limitations:
        lines.extend(["", "Verified Limitations:"])
        for lim in report.limitations:
            lines.append(f"  - {lim}")

    return "\n".join(lines)
