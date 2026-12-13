"""Mocked native Linux, virtual machine, error-handling, and privacy-leakage tests."""

from __future__ import annotations

import json
from dataclasses import dataclass

from hardwaregpt.cli import format_snapshot_text
from hardwaregpt.inspectors.bios import inspect_bios
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.gpu import inspect_gpu
from hardwaregpt.inspectors.lshw_common import SanitizedLshwData, parse_lshw_sanitized
from hardwaregpt.inspectors.memory_advanced import inspect_advanced_memory
from hardwaregpt.inspectors.motherboard import inspect_motherboard
from hardwaregpt.inspectors.system import collect_hardware_snapshot
from hardwaregpt.models import CommandResult, EnvironmentInfo
from hardwaregpt.security.command_runner import (
    CommandExecutionError,
    CommandOutputLimitError,
    CommandTimeoutError,
)
from hardwaregpt.security.path_reader import PathReadResult


@dataclass
class FakeCommandResponse:
    stdout: str = ""
    error: Exception | None = None


class FakeRunner:
    """Deterministic fake CommandRunner tracking command call counts."""

    def __init__(
        self,
        responses: dict[str, FakeCommandResponse],
        available_optional: set[str] | None = None,
    ) -> None:
        self._responses = responses
        self._available_optional = available_optional or set()
        self.call_counts: dict[str, int] = {}

    def is_available(self, command_id: str) -> bool:
        return command_id in self._responses and (
            command_id in self._available_optional
            or command_id
            in {
                "uname_all",
                "proc_version",
                "lscpu_json",
                "free_bytes",
                "lsblk_json",
                "df_bytes",
                "lspci_vmm",
                "lshw_json",
            }
        )

    def run(self, command_id: str, **kwargs: object) -> CommandResult:
        self.call_counts[command_id] = self.call_counts.get(command_id, 0) + 1
        resp = self._responses[command_id]
        if resp.error is not None:
            raise resp.error
        return CommandResult(
            command_id=command_id,
            executable=f"/usr/bin/{command_id}",
            args=(),
            returncode=0,
            stdout=resp.stdout,
            stderr="",
            duration_ms=1.0,
        )


class FakePathReader:
    """Deterministic fake ApprovedPathReader."""

    def __init__(
        self,
        text_values: dict[str, PathReadResult] | None = None,
        dxg_exists: bool = False,
    ) -> None:
        self._text_values = text_values or {}
        self._dxg_exists = dxg_exists

    def read_text(self, path_id: str) -> PathReadResult:
        return self._text_values.get(
            path_id,
            PathReadResult(path_id=path_id, status="missing", exists=False),
        )

    def check_device_presence(self, path_id: str) -> PathReadResult:
        return PathReadResult(
            path_id=path_id,
            status="available" if self._dxg_exists else "missing",
            exists=self._dxg_exists,
        )


def _native_lscpu_json(hypervisor: str | None = None) -> str:
    entries = [
        {"field": "Architecture:", "data": "x86_64"},
        {"field": "CPU(s):", "data": "16"},
        {"field": "Model name:", "data": "AMD Ryzen 7 7840U"},
        {"field": "Vendor ID:", "data": "AuthenticAMD"},
        {"field": "Core(s) per socket:", "data": "8"},
        {"field": "Thread(s) per core:", "data": "2"},
        {"field": "Socket(s):", "data": "1"},
    ]
    if hypervisor:
        entries.append({"field": "Hypervisor vendor:", "data": hypervisor})
        entries.append({"field": "Virtualization type:", "data": "full"})
    return json.dumps({"lscpu": entries})


def test_environment_distinguishes_non_wsl_vm_and_native_linux_without_bare_metal_assumption() -> None:
    vm_runner = FakeRunner(
        {
            "uname_all": FakeCommandResponse("Linux kvm-guest 6.8.0-generic #1 SMP x86_64 GNU/Linux"),
            "proc_version": FakeCommandResponse("Linux version 6.8.0-generic"),
            "lscpu_json": FakeCommandResponse(_native_lscpu_json(hypervisor="KVM")),
        }
    )
    vm_env = inspect_environment(vm_runner)
    assert vm_env.is_wsl is False
    assert vm_env.scope == "virtual_machine"

    native_runner = FakeRunner(
        {
            "uname_all": FakeCommandResponse("Linux laptop 6.8.0-generic #1 SMP x86_64 GNU/Linux"),
            "proc_version": FakeCommandResponse("Linux version 6.8.0-generic"),
            "lscpu_json": FakeCommandResponse(_native_lscpu_json(hypervisor=None)),
        }
    )
    native_env = inspect_environment(native_runner)
    assert native_env.scope == "native_linux_host"
    assert "not assumed" in native_env.scope_note.lower()


def test_wsl_microsoft_basic_render_driver_never_classified_as_physical_gpu() -> None:
    wsl_env = EnvironmentInfo(
        hostname="ARK",
        kernel_release="6.18.58.1-microsoft-standard-WSL2",
        kernel_version="Linux version 6.18.58.1-microsoft-standard-WSL2",
        architecture="x86_64",
        is_wsl=True,
        wsl_version="WSL2",
        hypervisor_vendor="Microsoft",
        virtualization_type="full",
        scope="wsl_virtual_guest",
        scope_note="WSL2",
    )
    lspci_out = (
        "Slot:\t5fa6:00:00.0\n"
        "Class:\t3D controller [0302]\n"
        "Vendor:\tMicrosoft Corporation [1414]\n"
        "Device:\tBasic Render Driver [008e]\n"
    )
    lshw_out = json.dumps(
        [
            {
                "id": "display",
                "class": "display",
                "vendor": "Microsoft Corporation",
                "product": "Basic Render Driver",
                "businfo": "pci@5fa6:00:00.0",
                "configuration": {"driver": "dxgkrnl"},
            }
        ]
    )
    runner = FakeRunner(
        {
            "lspci_vmm": FakeCommandResponse(lspci_out),
            "lshw_json": FakeCommandResponse(lshw_out),
        }
    )
    reader = FakePathReader(dxg_exists=True)
    gpu = inspect_gpu(runner, environment=wsl_env, path_reader=reader)

    assert gpu.status == "partial"
    assert gpu.physical_gpus == []
    assert gpu.dxg_interface_present is True
    assert len(gpu.virtual_or_paravirtual_adapters) == 1
    adapter = gpu.virtual_or_paravirtual_adapters[0]
    assert adapter.adapter_kind == "wsl_paravirtualized_adapter"
    assert adapter.is_virtual_or_paravirtual is True
    assert adapter.vram_total_mb is None


def test_wsl_nvidia_smi_adds_physical_gpu_while_keeping_basic_render_virtual() -> None:
    wsl_env = EnvironmentInfo(
        hostname="ARK",
        kernel_release="6.18.58.1-microsoft-standard-WSL2",
        kernel_version="Linux version 6.18.58.1-microsoft-standard-WSL2",
        architecture="x86_64",
        is_wsl=True,
        wsl_version="WSL2",
        hypervisor_vendor="Microsoft",
        virtualization_type="full",
        scope="wsl_virtual_guest",
        scope_note="WSL2",
    )
    lspci_out = (
        "Slot:\t5fa6:00:00.0\n"
        "Class:\t3D controller [0302]\n"
        "Vendor:\tMicrosoft Corporation [1414]\n"
        "Device:\tBasic Render Driver [008e]\n"
    )
    runner = FakeRunner(
        {
            "lspci_vmm": FakeCommandResponse(lspci_out),
            "lshw_json": FakeCommandResponse("[]"),
            "nvidia_smi_wsl": FakeCommandResponse("NVIDIA GeForce RTX 4060 Laptop GPU, 560.81, 8188\n"),
        },
        available_optional={"nvidia_smi_wsl"},
    )
    gpu = inspect_gpu(
        runner,
        environment=wsl_env,
        path_reader=FakePathReader(dxg_exists=True),
    )
    assert gpu.status == "available"
    assert len(gpu.physical_gpus) == 1
    assert gpu.physical_gpus[0].name == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert gpu.physical_gpus[0].vram_total_mb == 8188
    assert gpu.physical_gpus[0].scope == "wsl_paravirtualized"
    assert len(gpu.virtual_or_paravirtual_adapters) == 1


def test_native_linux_snapshot_single_lshw_call_and_zero_sensitive_leakage() -> None:
    secret_serial = "SECRET-BOARD-SERIAL-9988"
    secret_uuid = "12345678-1234-5678-90AB-CDEF12345678"
    secret_asset = "CORP-ASSET-TAG-4455"
    secret_mac = "aa:bb:cc:dd:ee:ff"

    lshw_with_secrets = json.dumps(
        {
            "id": "laptop",
            "class": "system",
            "vendor": "LENOVO",
            "product": "ThinkPad T14",
            "serial": secret_serial,
            "uuid": secret_uuid,
            "children": [
                {
                    "id": "core",
                    "class": "bus",
                    "vendor": "LENOVO",
                    "product": "20S0CTO1WW",
                    "version": "SDK0J40697 WIN",
                    "serial": secret_serial,
                    "children": [
                        {
                            "id": "firmware",
                            "class": "memory",
                            "vendor": "LENOVO",
                            "version": "N2XET40W (1.30)",
                            "date": "10/01/2025",
                        },
                        {
                            "id": "display",
                            "class": "display",
                            "vendor": "Intel Corporation",
                            "product": "CometLake-U GT2 [UHD Graphics]",
                            "businfo": "pci@0000:00:02.0",
                            "configuration": {"driver": "i915"},
                        },
                    ],
                },
                {
                    "id": "network",
                    "class": "network",
                    "serial": secret_mac,
                },
            ],
        }
    )

    dmidecode_mem = (
        "Handle 0x0010, DMI type 16, 23 bytes\n"
        "Physical Memory Array\n"
        "\tLocation: System Board Or Motherboard\n"
        "\tMaximum Capacity: 64 GB\n"
        "\tNumber Of Devices: 2\n\n"
        "Handle 0x0011, DMI type 17, 84 bytes\n"
        "Memory Device\n"
        "\tTotal Width: 64 bits\n"
        "\tSize: 16 GB\n"
        "\tForm Factor: SODIMM\n"
        "\tLocator: ChannelA-DIMM0\n"
        "\tBank Locator: BANK 0\n"
        "\tType: DDR4\n"
        "\tSpeed: 3200 MT/s\n"
        "\tManufacturer: Samsung\n"
        f"\tSerial Number: {secret_serial}\n"
        f"\tAsset Tag: {secret_asset}\n"
        "\tPart Number: M471A2K43DB1-CWE\n"
        "\tConfigured Memory Speed: 2667 MT/s\n\n"
        "Handle 0x0012, DMI type 17, 84 bytes\n"
        "Memory Device\n"
        "\tSize: No Module Installed\n"
        "\tLocator: ChannelB-DIMM0\n"
        "\tBank Locator: BANK 2\n"
        "\tType: Unknown\n"
        "\tSpeed: Unknown\n"
    )

    lspci_native = (
        "Slot:\t0000:00:02.0\n"
        "Class:\tVGA compatible controller [0300]\n"
        "Vendor:\tIntel Corporation [8086]\n"
        "Device:\tCometLake-U GT2 [UHD Graphics] [9b41]\n"
    )

    runner = FakeRunner(
        {
            "uname_all": FakeCommandResponse("Linux thinkpad 6.8.0-generic #1 SMP x86_64 GNU/Linux"),
            "proc_version": FakeCommandResponse("Linux version 6.8.0-generic"),
            "lscpu_json": FakeCommandResponse(_native_lscpu_json(hypervisor=None)),
            "free_bytes": FakeCommandResponse(
                "               total used free shared buff/cache available\n"
                "Mem: 16777216000 4000000000 8000000000 1000000 4777216000 12000000000\n"
                "Swap: 4294967296 0 4294967296\n"
            ),
            "lsblk_json": FakeCommandResponse(
                json.dumps(
                    {
                        "blockdevices": [
                            {
                                "name": "nvme0n1",
                                "size": 512110190592,
                                "type": "disk",
                                "mountpoint": "/",
                                "model": "SAMSUNG MZVL2512",
                                "tran": "nvme",
                            }
                        ]
                    }
                )
            ),
            "df_bytes": FakeCommandResponse(
                "Filesystem 1-blocks Used Available Capacity Mounted on\n"
                "/dev/nvme0n1p2 500000000000 100000000000 400000000000 20% /\n"
            ),
            "lspci_vmm": FakeCommandResponse(lspci_native),
            "lshw_json": FakeCommandResponse(lshw_with_secrets),
            "dmidecode_memory": FakeCommandResponse(dmidecode_mem),
        },
        available_optional={"dmidecode_memory"},
    )

    reader = FakePathReader(
        text_values={
            "dmi_board_vendor": PathReadResult("dmi_board_vendor", "available", "LENOVO", True),
            "dmi_board_name": PathReadResult("dmi_board_name", "available", "20S0CTO1WW", True),
            "dmi_board_version": PathReadResult("dmi_board_version", "available", "SDK0J40697 WIN", True),
            "dmi_sys_vendor": PathReadResult("dmi_sys_vendor", "available", "LENOVO", True),
            "dmi_product_name": PathReadResult("dmi_product_name", "available", "ThinkPad T14", True),
            "dmi_bios_vendor": PathReadResult("dmi_bios_vendor", "available", "LENOVO", True),
            "dmi_bios_version": PathReadResult("dmi_bios_version", "available", "N2XET40W (1.30)", True),
            "dmi_bios_date": PathReadResult("dmi_bios_date", "available", "10/01/2025", True),
        },
        dxg_exists=False,
    )

    snapshot = collect_hardware_snapshot(runner, path_reader=reader)

    # Performance invariant: lshw executed at most once per snapshot.
    assert runner.call_counts["lshw_json"] == 1

    # Native hardware accuracy checks.
    assert snapshot.gpu.status == "available"
    assert len(snapshot.gpu.physical_gpus) == 1
    assert snapshot.gpu.physical_gpus[0].driver == "i915"
    assert snapshot.gpu.physical_gpus[0].vram_total_mb is None  # Never guessed as 0!

    assert snapshot.memory_hardware.status == "available"
    assert snapshot.memory_hardware.slots_total == 2
    assert snapshot.memory_hardware.slots_populated == 1
    assert snapshot.memory_hardware.max_capacity_bytes == 64 * (1024**3)
    assert snapshot.memory_hardware.modules[0].memory_type == "DDR4"
    assert snapshot.memory_hardware.modules[0].speed_mts == 3200
    assert snapshot.memory_hardware.modules[0].configured_speed_mts == 2667
    assert snapshot.memory_hardware.modules[1].populated is False
    assert snapshot.memory_hardware.modules[1].size_bytes is None  # Unknown/empty -> None, not 0

    assert snapshot.motherboard.status == "available"
    assert snapshot.motherboard.manufacturer == "LENOVO"
    assert snapshot.motherboard.model == "20S0CTO1WW"

    assert snapshot.bios.status == "available"
    assert snapshot.bios.vendor == "LENOVO"
    assert snapshot.bios.version == "N2XET40W (1.30)"
    assert snapshot.bios.release_date == "10/01/2025"

    # Privacy invariant: zero leakage in JSON or text output.
    dumped_json = snapshot.model_dump_json()
    dumped_text = format_snapshot_text(snapshot)
    for forbidden in (secret_serial, secret_uuid, secret_asset, secret_mac, "M471A2K43DB1-CWE"):
        assert forbidden not in dumped_json
        assert forbidden not in dumped_text


def test_malformed_and_failing_commands_degrade_gracefully() -> None:
    runner = FakeRunner(
        {
            "uname_all": FakeCommandResponse("Linux host 6.8.0 #1 SMP x86_64 GNU/Linux"),
            "proc_version": FakeCommandResponse("Linux version 6.8.0"),
            "lscpu_json": FakeCommandResponse(_native_lscpu_json()),
            "free_bytes": FakeCommandResponse(
                "total used free shared buff/cache available\n"
                "Mem: 1000 100 900 0 0 900\nSwap: 0 0 0\n"
            ),
            "lsblk_json": FakeCommandResponse(json.dumps({"blockdevices": []})),
            "df_bytes": FakeCommandResponse("Filesystem 1-blocks Used Available Capacity Mounted on\n"),
            "lspci_vmm": FakeCommandResponse(error=CommandTimeoutError("timed out")),
            "lshw_json": FakeCommandResponse(stdout="{malformed-json"),
            "dmidecode_memory": FakeCommandResponse(error=CommandExecutionError("Can't read /dev/mem")),
            "dmidecode_baseboard": FakeCommandResponse(error=CommandOutputLimitError("limit exceeded")),
            "dmidecode_bios": FakeCommandResponse(error=CommandExecutionError("permission denied")),
        },
        available_optional={"dmidecode_memory", "dmidecode_baseboard", "dmidecode_bios"},
    )
    reader = FakePathReader()

    snapshot = collect_hardware_snapshot(runner, path_reader=reader)
    assert snapshot.gpu.status == "unavailable"
    assert snapshot.memory_hardware.status == "unavailable"
    assert snapshot.motherboard.status == "unavailable"
    assert snapshot.bios.status == "unavailable"
    assert snapshot.memory_hardware.slots_total is None
    assert snapshot.memory_hardware.max_capacity_bytes is None


def test_lshw_sanitized_parser_handles_malformed_and_placeholders() -> None:
    malformed = parse_lshw_sanitized("not valid json")
    assert malformed.available is False
    assert "Malformed" in (malformed.unavailable_reason or "")

    # Aggregate lshw system memory alone must NOT invent RAM slots or max capacity.
    agg_only = SanitizedLshwData(available=True)
    mem_adv = inspect_advanced_memory(
        FakeRunner({}),
        lshw_data=agg_only,
    )
    assert mem_adv.status == "unavailable"
    assert mem_adv.slots_total is None
    assert mem_adv.max_capacity_bytes is None

    # Placeholder DMI strings must become None rather than fake manufacturer names.
    reader = FakePathReader(
        text_values={
            "dmi_board_vendor": PathReadResult("dmi_board_vendor", "available", "To be filled by O.E.M.", True),
            "dmi_board_name": PathReadResult("dmi_board_name", "available", "Default string", True),
        }
    )
    board = inspect_motherboard(FakeRunner({}), path_reader=reader, lshw_data=agg_only)
    assert board.manufacturer is None
    assert board.model is None
    assert board.status == "unavailable"

    bios = inspect_bios(FakeRunner({}), path_reader=reader, lshw_data=agg_only)
    assert bios.status == "unavailable"
