"""Command-line interface for HardwareGPT Phase 1."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from hardwaregpt.inspectors.system import collect_hardware_snapshot
from hardwaregpt.models import HardwareSnapshot


def _fmt_gib(num_bytes: int) -> str:
    gib = num_bytes / (1024**3)
    mib = num_bytes / (1024**2)
    if gib >= 1.0:
        return f"{gib:.2f} GiB ({num_bytes:,} B)"
    return f"{mib:.2f} MiB ({num_bytes:,} B)"


def format_snapshot_text(snapshot: HardwareSnapshot, section: str = "all") -> str:
    """Format a HardwareSnapshot as a human-readable report."""
    lines: list[str] = []
    lines.append("HardwareGPT - Phase 1 Linux Hardware Inspection")
    lines.append("=" * 56)
    lines.append(f"Collected (UTC): {snapshot.collected_at_utc.isoformat()}")

    if section in ("all", "env"):
        env = snapshot.environment
        lines.append("")
        lines.append("[Environment & Virtualization Boundary]")
        lines.append(f"  Hostname:            {env.hostname}")
        lines.append(f"  Architecture:        {env.architecture}")
        lines.append(f"  Kernel Release:      {env.kernel_release}")
        lines.append(f"  WSL Detected:        {env.is_wsl} ({env.wsl_version or 'N/A'})")
        lines.append(f"  Hypervisor Vendor:   {env.hypervisor_vendor or 'None'}")
        lines.append(f"  Virtualization Type: {env.virtualization_type or 'None'}")
        lines.append(f"  Hardware Scope:      {env.scope}")
        lines.append(f"  Boundary Note:       {env.scope_note}")

    if section in ("all", "cpu"):
        cpu = snapshot.cpu
        lines.append("")
        lines.append("[CPU Inspection]")
        lines.append(f"  Model:               {cpu.model_name}")
        lines.append(f"  Vendor / Arch:       {cpu.vendor_id or 'N/A'} / {cpu.architecture}")
        lines.append(
            f"  Topology (VM-visible): {cpu.logical_cpus} logical CPUs "
            f"(sockets={cpu.sockets}, cores/socket={cpu.cores_per_socket}, "
            f"threads/core={cpu.threads_per_core})"
        )
        lines.append(
            f"  Caches:              L1d={cpu.l1d_cache or 'N/A'}, L1i={cpu.l1i_cache or 'N/A'}, "
            f"L2={cpu.l2_cache or 'N/A'}, L3={cpu.l3_cache or 'N/A'}"
        )
        lines.append(f"  Scope:               {cpu.scope}")
        for note in cpu.notes:
            lines.append(f"  Note:                {note}")

    if section in ("all", "memory"):
        mem = snapshot.memory
        lines.append("")
        lines.append("[Memory & Swap Inspection]")
        lines.append(f"  Total RAM (VM):      {_fmt_gib(mem.total_bytes)}")
        lines.append(f"  Used RAM:            {_fmt_gib(mem.used_bytes)}")
        lines.append(f"  Available RAM:       {_fmt_gib(mem.available_bytes)}")
        lines.append(f"  Buffers/Cache:       {_fmt_gib(mem.buffers_cached_bytes)}")
        lines.append(f"  Swap Total (VM):     {_fmt_gib(mem.swap_total_bytes)}")
        lines.append(f"  Swap Used:           {_fmt_gib(mem.swap_used_bytes)}")
        lines.append(f"  Scope:               {mem.scope}")
        for note in mem.notes:
            lines.append(f"  Note:                {note}")

    if section in ("all", "storage"):
        storage = snapshot.storage
        lines.append("")
        lines.append("[Storage Inspection]")
        lines.append(f"  Scope:               {storage.scope}")
        lines.append("  Block Devices (lsblk):")
        for dev in storage.block_devices:
            tag = "virtual" if dev.is_virtual_disk else "physical/unclassified"
            mount = dev.mountpoint or "-"
            model = dev.model or "N/A"
            lines.append(
                f"    - {dev.name:<6} type={dev.device_type:<5} size={_fmt_gib(dev.size_bytes):<24} "
                f"model={model:<14} scope={tag} mount={mount}"
            )

        wsl_roots = [fs for fs in storage.filesystems if fs.classification == "wsl_virtual_root"]
        win_drives = [fs for fs in storage.filesystems if fs.classification == "windows_host_drive"]
        other_fs = [fs for fs in storage.filesystems if fs.classification == "linux_filesystem"]

        if wsl_roots:
            lines.append("  WSL Virtual Root Filesystem(s):")
            for fs in wsl_roots:
                lines.append(
                    f"    - {fs.target} ({fs.source}): used {_fmt_gib(fs.used_bytes)} / "
                    f"size {_fmt_gib(fs.size_bytes)} ({fs.capacity_percent})"
                )

        if win_drives:
            lines.append("  Windows Host Drive Mounts (9P/drvfs, not raw disks):")
            for fs in win_drives:
                lines.append(
                    f"    - {fs.target} <- {fs.source}: avail {_fmt_gib(fs.available_bytes)} / "
                    f"size {_fmt_gib(fs.size_bytes)} ({fs.capacity_percent} used)"
                )

        if other_fs:
            lines.append("  Other Linux Filesystems:")
            for fs in other_fs:
                lines.append(
                    f"    - {fs.target} ({fs.source}): size {_fmt_gib(fs.size_bytes)} ({fs.capacity_percent} used)"
                )

        for note in storage.notes:
            lines.append(f"  Note:                {note}")

    if section == "all" and snapshot.limitations:
        lines.append("")
        lines.append("[Phase 1 Limitations]")
        for item in snapshot.limitations:
            lines.append(f"  - {item}")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="hardwaregpt",
        description="HardwareGPT Phase 1: Read-only Linux hardware inspector.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured Pydantic JSON output instead of human-readable text.",
    )
    parser.add_argument(
        "--section",
        choices=("all", "env", "cpu", "memory", "storage"),
        default="all",
        help="Select which inspection section to display (text mode).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    snapshot = collect_hardware_snapshot()
    if args.json:
        print(snapshot.model_dump_json(indent=2))
    else:
        print(format_snapshot_text(snapshot, section=args.section))
    return 0


if __name__ == "__main__":
    sys.exit(main())
