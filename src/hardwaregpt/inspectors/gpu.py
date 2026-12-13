"""GPU and display adapter inspector with WSL2 paravirtualization awareness."""

from __future__ import annotations

import re

from hardwaregpt.inspectors.lshw_common import SanitizedLshwData, collect_sanitized_lshw
from hardwaregpt.models import EnvironmentInfo, GpuDeviceInfo, GpuInfo, HardwareScope
from hardwaregpt.security.command_runner import (
    CommandExecutionError,
    CommandRunner,
    CommandSecurityError,
)
from hardwaregpt.security.path_reader import ApprovedPathReader

_BRACKET_ID_RE = re.compile(r"\s*\[([0-9a-fA-F]{4})\]\s*$")
_DISPLAY_CLASSES = ("VGA compatible controller", "3D controller", "Display controller")


def _split_name_and_id(raw_value: str | None) -> tuple[str | None, str | None]:
    if not raw_value:
        return None, None
    cleaned = raw_value.strip()
    match = _BRACKET_ID_RE.search(cleaned)
    if not match:
        return cleaned or None, None
    hex_id = match.group(1).lower()
    text = cleaned[: match.start()].strip() or None
    return text, hex_id


def parse_lspci_vmm(raw_output: str) -> list[dict[str, str]]:
    """Parse `lspci -vmm -nn` stanzas into normalized PCI device dicts."""
    devices: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in raw_output.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                devices.append(current)
                current = {}
            continue
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        current[key.strip()] = val.strip()
    if current:
        devices.append(current)
    return devices


def parse_nvidia_smi_csv(raw_output: str) -> list[tuple[str, str | None, int | None]]:
    """Parse non-identifying `nvidia-smi` CSV lines: name, driver_version, memory.total."""
    gpus: list[tuple[str, str | None, int | None]] = []
    for line in raw_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0]
        if not name or name.startswith("["):
            continue
        driver_ver = parts[1] if parts[1] and parts[1].lower() not in {"n/a", "[n/a]"} else None
        vram_mb: int | None = None
        try:
            parsed_mb = int(float(parts[2]))
            if parsed_mb > 0:
                vram_mb = parsed_mb
        except ValueError:
            vram_mb = None
        gpus.append((name, driver_ver, vram_mb))
    return gpus


def _is_display_class(pci_class: str | None) -> bool:
    if not pci_class:
        return False
    lowered = pci_class.lower()
    return any(lowered.startswith(prefix.lower()) for prefix in _DISPLAY_CLASSES)


def _is_microsoft_basic_render(vendor: str | None, name: str | None, pci_ids: str | None) -> bool:
    if pci_ids == "1414:008e":
        return True
    v_low = (vendor or "").lower()
    n_low = (name or "").lower()
    return "microsoft" in v_low and "basic render driver" in n_low


def _is_virtual_display(vendor: str | None, name: str | None, driver: str | None) -> bool:
    combined = " ".join(filter(None, (vendor, name, driver))).lower()
    return any(
        token in combined
        for token in (
            "virtio",
            "qxl",
            "bochs",
            "vmware svga",
            "virtualbox",
            "microsoft hyper-v",
            "basic render driver",
            "dxgkrnl",
        )
    )


def inspect_gpu(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
    path_reader: ApprovedPathReader | None = None,
    lshw_data: SanitizedLshwData | None = None,
) -> GpuInfo:
    """Inspect GPUs and display adapters without misclassifying virtual adapters."""
    active_runner = runner or CommandRunner()
    active_reader = path_reader or ApprovedPathReader()
    is_wsl = environment.is_wsl if environment is not None else False
    env_scope: HardwareScope = environment.scope if environment is not None else "unknown"

    sources: list[str] = []
    notes: list[str] = []
    physical_gpus: list[GpuDeviceInfo] = []
    virtual_adapters: list[GpuDeviceInfo] = []

    dxg_result = active_reader.check_device_presence("wsl_dxg_device")
    dxg_present = dxg_result.exists
    if dxg_present:
        sources.append("/dev/dxg")
        notes.append(
            "/dev/dxg device node is present, indicating a WSL2 GPU paravirtualization interface "
            "(this is not proof of a specific physical GPU model or VRAM capacity)."
        )

    shared_lshw = lshw_data if lshw_data is not None else collect_sanitized_lshw(active_runner)
    lshw_driver_by_slot: dict[str, str] = {}
    if shared_lshw.available:
        sources.append("lshw")
        for disp in shared_lshw.displays:
            if disp.businfo and disp.businfo.startswith("pci@") and disp.driver:
                lshw_driver_by_slot[disp.businfo.removeprefix("pci@")] = disp.driver

    # 1. Check optional nvidia-smi (both /usr/bin/nvidia-smi and /usr/lib/wsl/lib/nvidia-smi).
    for cmd_id, src_label in (
        ("nvidia_smi_wsl", "/usr/lib/wsl/lib/nvidia-smi"),
        ("nvidia_smi_bin", "/usr/bin/nvidia-smi"),
    ):
        if not active_runner.is_available(cmd_id):
            continue
        try:
            smi_res = active_runner.run(cmd_id)
            parsed_smi = parse_nvidia_smi_csv(smi_res.stdout)
            if parsed_smi:
                sources.append(src_label)
                gpu_scope: HardwareScope = (
                    "wsl_paravirtualized" if is_wsl else env_scope
                )
                for gpu_name, drv_ver, vram_mb in parsed_smi:
                    physical_gpus.append(
                        GpuDeviceInfo(
                            name=gpu_name,
                            vendor="NVIDIA",
                            driver="nvidia",
                            driver_version=drv_ver,
                            vram_total_mb=vram_mb,
                            adapter_kind="physical_gpu",
                            is_virtual_or_paravirtual=False,
                            scope=gpu_scope,
                            source=src_label,
                        )
                    )
                break
        except (CommandExecutionError, CommandSecurityError) as exc:
            notes.append(f"Optional {src_label} query unavailable: {exc}")

    # 2. Query lspci for PCI display controllers.
    lspci_failed_reason: str | None = None
    try:
        lspci_res = active_runner.run("lspci_vmm")
        sources.append("lspci")
        for stanza in parse_lspci_vmm(lspci_res.stdout):
            raw_class = stanza.get("Class")
            pci_class, _ = _split_name_and_id(raw_class)
            if not _is_display_class(pci_class):
                continue

            slot = stanza.get("Slot")
            vendor, vendor_id = _split_name_and_id(stanza.get("Vendor"))
            device_name, device_id = _split_name_and_id(stanza.get("Device"))
            pci_ids = f"{vendor_id}:{device_id}" if (vendor_id and device_id) else None
            driver = lshw_driver_by_slot.get(slot) if slot else None

            if _is_microsoft_basic_render(vendor, device_name, pci_ids):
                virtual_adapters.append(
                    GpuDeviceInfo(
                        name=device_name or "Basic Render Driver",
                        vendor=vendor or "Microsoft Corporation",
                        pci_slot=slot,
                        pci_class=pci_class,
                        pci_ids=pci_ids,
                        driver=driver,
                        adapter_kind="wsl_paravirtualized_adapter",
                        is_virtual_or_paravirtual=True,
                        scope="wsl_paravirtualized",
                        source="lspci",
                    )
                )
                notes.append(
                    "Microsoft Corporation Basic Render Driver (dxgkrnl) is a WSL2 paravirtualized "
                    "display adapter, not a physical GPU."
                )
            elif _is_virtual_display(vendor, device_name, driver):
                virtual_adapters.append(
                    GpuDeviceInfo(
                        name=device_name or "Virtual Display Adapter",
                        vendor=vendor,
                        pci_slot=slot,
                        pci_class=pci_class,
                        pci_ids=pci_ids,
                        driver=driver,
                        adapter_kind="virtual_display_adapter",
                        is_virtual_or_paravirtual=True,
                        scope="virtual_machine" if not is_wsl else "wsl_virtual_guest",
                        source="lspci",
                    )
                )
            else:
                # Non-virtual PCI display device (e.g. physical GPU on native Linux).
                # Avoid duplicating if nvidia-smi already recorded an NVIDIA device on native Linux.
                already_from_smi = (
                    vendor is not None
                    and "nvidia" in vendor.lower()
                    and any("nvidia" in (g.vendor or "").lower() for g in physical_gpus)
                )
                if not already_from_smi:
                    physical_gpus.append(
                        GpuDeviceInfo(
                            name=device_name or "Unknown Display Controller",
                            vendor=vendor,
                            pci_slot=slot,
                            pci_class=pci_class,
                            pci_ids=pci_ids,
                            driver=driver,
                            adapter_kind="physical_gpu",
                            is_virtual_or_paravirtual=False,
                            scope=env_scope,
                            source="lspci",
                        )
                    )
    except (CommandExecutionError, CommandSecurityError) as exc:
        lspci_failed_reason = f"lspci query failed: {exc}"
        notes.append(lspci_failed_reason)

    # 3. Fallback to lshw displays if lspci failed completely.
    if lspci_failed_reason and shared_lshw.available:
        for disp in shared_lshw.displays:
            slot = disp.businfo.removeprefix("pci@") if disp.businfo and disp.businfo.startswith("pci@") else None
            if _is_microsoft_basic_render(disp.vendor, disp.product, None):
                virtual_adapters.append(
                    GpuDeviceInfo(
                        name=disp.product or "Basic Render Driver",
                        vendor=disp.vendor or "Microsoft Corporation",
                        pci_slot=slot,
                        pci_class=disp.description,
                        driver=disp.driver,
                        adapter_kind="wsl_paravirtualized_adapter",
                        is_virtual_or_paravirtual=True,
                        scope="wsl_paravirtualized",
                        source="lshw",
                    )
                )
            elif _is_virtual_display(disp.vendor, disp.product, disp.driver):
                virtual_adapters.append(
                    GpuDeviceInfo(
                        name=disp.product or "Virtual Display Adapter",
                        vendor=disp.vendor,
                        pci_slot=slot,
                        pci_class=disp.description,
                        driver=disp.driver,
                        adapter_kind="virtual_display_adapter",
                        is_virtual_or_paravirtual=True,
                        scope="wsl_virtual_guest" if is_wsl else "virtual_machine",
                        source="lshw",
                    )
                )
            else:
                physical_gpus.append(
                    GpuDeviceInfo(
                        name=disp.product or disp.description or "Unknown Display Controller",
                        vendor=disp.vendor,
                        pci_slot=slot,
                        pci_class=disp.description,
                        driver=disp.driver,
                        adapter_kind="physical_gpu",
                        is_virtual_or_paravirtual=False,
                        scope=env_scope,
                        source="lshw",
                    )
                )

    if physical_gpus:
        status = "available"
        overall_scope: HardwareScope = physical_gpus[0].scope
        unavailable_reason = None
    elif virtual_adapters or dxg_present:
        status = "partial"
        overall_scope = "wsl_paravirtualized" if (is_wsl or dxg_present) else "virtual_machine"
        unavailable_reason = (
            "Physical GPU model and VRAM are not directly exposed in this environment; "
            "only paravirtualized/virtual display interfaces were observed."
        )
    else:
        status = "unavailable"
        overall_scope = env_scope
        unavailable_reason = lspci_failed_reason or "No physical or virtual GPU devices detected."

    return GpuInfo(
        status=status,
        physical_gpus=physical_gpus,
        virtual_or_paravirtual_adapters=virtual_adapters,
        dxg_interface_present=dxg_present,
        scope=overall_scope,
        sources=sources,
        unavailable_reason=unavailable_reason,
        notes=notes,
    )
