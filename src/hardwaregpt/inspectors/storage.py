"""Storage block device and filesystem mount inspector."""

from __future__ import annotations

import json
import re
from typing import Any

from hardwaregpt.models import (
    BlockDeviceInfo,
    EnvironmentInfo,
    FilesystemClassification,
    FilesystemMountInfo,
    HardwareScope,
    StorageInfo,
)
from hardwaregpt.security.command_runner import CommandRunner

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:\\?$")


def _parse_block_device(node: dict[str, Any], *, is_wsl: bool) -> BlockDeviceInfo:
    raw_model = node.get("model")
    model = str(raw_model).strip() if raw_model is not None else None
    if model == "":
        model = None

    raw_tran = node.get("tran")
    transport = str(raw_tran).strip() if raw_tran is not None else None
    if transport == "":
        transport = None

    raw_mount = node.get("mountpoint")
    mountpoint = str(raw_mount).strip() if raw_mount is not None else None
    if mountpoint == "":
        mountpoint = None

    raw_size = node.get("size")
    size_bytes = int(raw_size) if raw_size is not None else 0

    is_virtual = bool(
        (model is not None and "virtual" in model.lower())
        or (is_wsl and transport is None)
    )

    children = [
        _parse_block_device(child, is_wsl=is_wsl)
        for child in node.get("children", []) or []
    ]

    return BlockDeviceInfo(
        name=str(node.get("name", "unknown")),
        size_bytes=size_bytes,
        device_type=str(node.get("type", "unknown")),
        mountpoint=mountpoint,
        model=model,
        transport=transport,
        is_virtual_disk=is_virtual,
        children=children,
    )


def parse_lsblk_json(raw_json: str, *, is_wsl: bool = False) -> list[BlockDeviceInfo]:
    """Parse `lsblk -J -b` JSON output into BlockDeviceInfo items."""
    payload = json.loads(raw_json)
    devices = payload.get("blockdevices", [])
    return [_parse_block_device(item, is_wsl=is_wsl) for item in devices]


def classify_mount(source: str, target: str) -> FilesystemClassification:
    """Classify a mounted filesystem by origin (WSL root, Windows drive, runtime, or Linux)."""
    if _WINDOWS_DRIVE_RE.match(source) and target.startswith("/mnt/"):
        return "windows_host_drive"
    if target == "/" and source.startswith("/dev/"):
        return "wsl_virtual_root"
    if (
        source in {"none", "rootfs", "tmpfs", "drivers"}
        or target.startswith("/mnt/wsl")
        or target.startswith("/usr/lib/wsl")
        or target.startswith("/run")
        or target == "/tmp"
    ):
        return "virtual_or_wsl_runtime"
    return "linux_filesystem"


def parse_df_bytes(raw_output: str) -> list[FilesystemMountInfo]:
    """Parse `df -B1 -P` output into FilesystemMountInfo entries."""
    mounts: list[FilesystemMountInfo] = []
    lines = raw_output.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("Filesystem"):
            continue
        parts = stripped.split(None, 5)
        if len(parts) < 6:
            continue
        source, size_s, used_s, avail_s, cap_s, target = parts
        mounts.append(
            FilesystemMountInfo(
                source=source,
                target=target,
                size_bytes=int(size_s),
                used_bytes=int(used_s),
                available_bytes=int(avail_s),
                capacity_percent=cap_s,
                classification=classify_mount(source, target),
            )
        )
    return mounts


def inspect_storage(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
) -> StorageInfo:
    """Inspect block devices and mounted filesystems via `lsblk` and `df`."""
    active_runner = runner or CommandRunner()
    lsblk_res = active_runner.run("lsblk_json")
    df_res = active_runner.run("df_bytes")

    is_wsl = environment.is_wsl if environment is not None else False
    scope: HardwareScope = (
        environment.scope if environment is not None else "unknown"
    )

    block_devices = parse_lsblk_json(lsblk_res.stdout, is_wsl=is_wsl)
    filesystems = parse_df_bytes(df_res.stdout)

    notes: list[str] = []
    if scope == "wsl_virtual_guest":
        notes.append(
            "Block devices reported by lsblk are Hyper-V virtual disks (VHDX) attached to WSL2, "
            "not physical NVMe/SATA controllers."
        )
        notes.append(
            "Windows host partitions (/mnt/c, /mnt/d, etc.) are accessed through Plan 9 / drvfs "
            "filesystem mounts; raw SMART health and physical partition tables are inaccessible inside WSL2."
        )

    return StorageInfo(
        block_devices=block_devices,
        filesystems=filesystems,
        scope=scope,
        notes=notes,
    )
