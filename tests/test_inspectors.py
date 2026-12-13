"""Unit and WSL2 integration tests for HardwareGPT inspectors."""

from __future__ import annotations

import json

from hardwaregpt.inspectors.cpu import inspect_cpu, parse_lscpu_json
from hardwaregpt.inspectors.environment import inspect_environment, parse_uname_output
from hardwaregpt.inspectors.memory import inspect_memory, parse_free_bytes
from hardwaregpt.inspectors.storage import (
    classify_mount,
    inspect_storage,
    parse_df_bytes,
    parse_lsblk_json,
)
from hardwaregpt.inspectors.system import collect_hardware_snapshot
from hardwaregpt.models import EnvironmentInfo
from hardwaregpt.security.command_runner import CommandRunner


def test_parse_uname_output() -> None:
    sample = (
        "Linux ARK 6.18.58.1-microsoft-standard-WSL2 "
        "#1 SMP PREEMPT_DYNAMIC Tue Oct 27 00:24:11 UTC 2026 x86_64 GNU/Linux\n"
    )
    hostname, release, arch = parse_uname_output(sample)
    assert hostname == "ARK"
    assert release == "6.18.58.1-microsoft-standard-WSL2"
    assert arch == "x86_64"


def test_parse_lscpu_json_distinguishes_wsl_and_native() -> None:
    wsl_payload = json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "CPU(s):", "data": "12"},
                {"field": "Model name:", "data": "Intel(R) Core(TM) i7-10810U CPU @ 1.10GHz"},
                {"field": "Vendor ID:", "data": "GenuineIntel"},
                {"field": "Core(s) per socket:", "data": "6"},
                {"field": "Thread(s) per core:", "data": "2"},
                {"field": "Socket(s):", "data": "1"},
                {"field": "Hypervisor vendor:", "data": "Microsoft"},
                {"field": "Virtualization type:", "data": "full"},
            ]
        }
    )
    wsl_cpu = parse_lscpu_json(wsl_payload)
    assert wsl_cpu.scope == "wsl_virtual_guest"
    assert wsl_cpu.logical_cpus == 12
    assert wsl_cpu.hypervisor_vendor == "Microsoft"
    assert any("vCPUs" in note for note in wsl_cpu.notes)

    native_env = EnvironmentInfo(
        hostname="workstation",
        kernel_release="6.8.0-generic",
        kernel_version="Linux version 6.8.0-generic",
        architecture="x86_64",
        is_wsl=False,
        wsl_version=None,
        hypervisor_vendor=None,
        virtualization_type=None,
        scope="native_linux_host",
        scope_note="Native Linux host",
    )
    native_payload = json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "CPU(s):", "data": "16"},
                {"field": "Model name:", "data": "AMD Ryzen 7"},
            ]
        }
    )
    native_cpu = parse_lscpu_json(native_payload, environment=native_env)
    assert native_cpu.scope == "native_linux_host"
    assert native_cpu.notes == []


def test_parse_free_bytes() -> None:
    sample = (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:      8154517504   626089984  7472787456     4337664   212926464  7528427520\n"
        "Swap:     2147483648           0  2147483648\n"
    )
    mem = parse_free_bytes(sample)
    assert mem.total_bytes == 8154517504
    assert mem.available_bytes == 7528427520
    assert mem.swap_total_bytes == 2147483648


def test_parse_lsblk_and_df_classifications() -> None:
    lsblk_sample = json.dumps(
        {
            "blockdevices": [
                {
                    "name": "sdd",
                    "size": 1099511627776,
                    "type": "disk",
                    "mountpoint": "/mnt/wslg/distro",
                    "model": "Virtual Disk",
                    "tran": None,
                }
            ]
        }
    )
    devices = parse_lsblk_json(lsblk_sample, is_wsl=True)
    assert len(devices) == 1
    assert devices[0].is_virtual_disk is True
    assert devices[0].size_bytes == 1099511627776

    df_sample = (
        "Filesystem          1-blocks         Used     Available Capacity Mounted on\n"
        "/dev/sdd       1081101176832   2193629184 1023915192320       1% /\n"
        "C:\\             155764609024 151265513472    4499095552      98% /mnt/c\n"
        "tmpfs             4077260800            0    4077260800       0% /tmp\n"
    )
    mounts = parse_df_bytes(df_sample)
    assert [m.classification for m in mounts] == [
        "wsl_virtual_root",
        "windows_host_drive",
        "virtual_or_wsl_runtime",
    ]
    assert classify_mount("/dev/nvme0n1p2", "/home") == "linux_filesystem"


def test_live_wsl_environment_and_snapshot_integration() -> None:
    runner = CommandRunner()
    env = inspect_environment(runner)
    cpu = inspect_cpu(runner, environment=env)
    mem = inspect_memory(runner, environment=env)
    storage = inspect_storage(runner, environment=env)
    snapshot = collect_hardware_snapshot(runner)

    assert env.is_wsl is True
    assert env.wsl_version == "WSL2"
    assert env.scope == "wsl_virtual_guest"
    assert "WSL2" in env.scope_note

    assert cpu.logical_cpus > 0
    assert cpu.model_name != "unknown"
    assert cpu.scope == "wsl_virtual_guest"

    assert mem.total_bytes > 0
    assert mem.available_bytes > 0
    assert mem.scope == "wsl_virtual_guest"

    assert len(storage.block_devices) > 0
    assert any(dev.is_virtual_disk for dev in storage.block_devices)
    assert any(fs.classification == "wsl_virtual_root" for fs in storage.filesystems)
    assert snapshot.environment.hostname == env.hostname
    assert len(snapshot.limitations) >= 3
