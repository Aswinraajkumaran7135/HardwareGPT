"""Motherboard manufacturer and model inspector."""

from __future__ import annotations

from hardwaregpt.inspectors.lshw_common import SanitizedLshwData, collect_sanitized_lshw
from hardwaregpt.models import EnvironmentInfo, HardwareScope, MotherboardInfo
from hardwaregpt.security.command_runner import (
    CommandExecutionError,
    CommandRunner,
    CommandSecurityError,
)
from hardwaregpt.security.path_reader import ApprovedPathReader

_PLACEHOLDER_DMI_STRINGS = {
    "to be filled by o.e.m.",
    "default string",
    "not specified",
    "none",
    "unknown",
    "system manufacturer",
    "system product name",
}


def _clean_dmi_field(value: str | None) -> str | None:
    if not value:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in _PLACEHOLDER_DMI_STRINGS:
        return None
    return stripped


def parse_dmidecode_baseboard(raw_output: str) -> tuple[str | None, str | None, str | None]:
    """Extract (manufacturer, product_name, version) from `dmidecode -t baseboard`."""
    manufacturer: str | None = None
    product: str | None = None
    version: str | None = None
    in_baseboard = False

    for line in raw_output.splitlines():
        stripped = line.strip()
        if stripped == "Base Board Information":
            in_baseboard = True
            continue
        if not stripped:
            if in_baseboard:
                break
            continue
        if in_baseboard and ":" in stripped:
            key, val = stripped.split(":", 1)
            k = key.strip()
            if k == "Manufacturer":
                manufacturer = _clean_dmi_field(val)
            elif k == "Product Name":
                product = _clean_dmi_field(val)
            elif k == "Version":
                version = _clean_dmi_field(val)
    return manufacturer, product, version


def inspect_motherboard(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
    path_reader: ApprovedPathReader | None = None,
    lshw_data: SanitizedLshwData | None = None,
) -> MotherboardInfo:
    """Inspect motherboard manufacturer and model from approved DMI/lshw sources."""
    active_runner = runner or CommandRunner()
    active_reader = path_reader or ApprovedPathReader()
    is_wsl = environment.is_wsl if environment is not None else False
    env_scope: HardwareScope = environment.scope if environment is not None else "unknown"

    sources: list[str] = []
    notes: list[str] = []

    board_vendor_res = active_reader.read_text("dmi_board_vendor")
    board_name_res = active_reader.read_text("dmi_board_name")
    board_ver_res = active_reader.read_text("dmi_board_version")
    sys_vendor_res = active_reader.read_text("dmi_sys_vendor")
    product_name_res = active_reader.read_text("dmi_product_name")

    manufacturer = _clean_dmi_field(board_vendor_res.value)
    model = _clean_dmi_field(board_name_res.value)
    version = _clean_dmi_field(board_ver_res.value)
    system_vendor = _clean_dmi_field(sys_vendor_res.value)
    system_product = _clean_dmi_field(product_name_res.value)

    if any((manufacturer, model, version, system_vendor, system_product)):
        sources.append("sysfs_dmi")

    # 2. Check shared sanitized lshw board/system metadata for any missing fields.
    shared_lshw = lshw_data if lshw_data is not None else collect_sanitized_lshw(active_runner)
    if shared_lshw.available:
        b = shared_lshw.board
        used_lshw = False
        if not manufacturer and _clean_dmi_field(b.board_vendor):
            manufacturer = _clean_dmi_field(b.board_vendor)
            used_lshw = True
        if not model and _clean_dmi_field(b.board_product):
            model = _clean_dmi_field(b.board_product)
            used_lshw = True
        if not version and _clean_dmi_field(b.board_version):
            version = _clean_dmi_field(b.board_version)
            used_lshw = True
        if not system_vendor and _clean_dmi_field(b.system_vendor):
            system_vendor = _clean_dmi_field(b.system_vendor)
            used_lshw = True
        if not system_product and _clean_dmi_field(b.system_product):
            system_product = _clean_dmi_field(b.system_product)
            used_lshw = True
        if used_lshw:
            sources.append("lshw")

    # 3. Optional dmidecode_baseboard fallback if board manufacturer/model still missing.
    if (not manufacturer or not model) and active_runner.is_available("dmidecode_baseboard"):
        try:
            dmi_res = active_runner.run("dmidecode_baseboard")
            dmi_mfg, dmi_model, dmi_ver = parse_dmidecode_baseboard(dmi_res.stdout)
            if dmi_mfg or dmi_model or dmi_ver:
                manufacturer = manufacturer or dmi_mfg
                model = model or dmi_model
                version = version or dmi_ver
                sources.append("dmidecode")
        except (CommandExecutionError, CommandSecurityError) as exc:
            notes.append(f"dmidecode baseboard query inaccessible: {exc}")

    if manufacturer and model:
        status = "available"
        unavailable_reason = None
    elif any((manufacturer, model, system_vendor, system_product)):
        status = "partial"
        unavailable_reason = "Partial motherboard/system DMI fields exposed; full board model unavailable."
    else:
        status = "unavailable"
        if is_wsl:
            unavailable_reason = (
                "Motherboard manufacturer and model are not exposed inside WSL2 "
                "(/sys/class/dmi/id is absent and dmidecode cannot read /dev/mem unprivileged)."
            )
        else:
            unavailable_reason = (
                "Motherboard manufacturer and model unavailable from /sys/class/dmi/id, lshw, or dmidecode."
            )

    return MotherboardInfo(
        status=status,
        manufacturer=manufacturer,
        model=model,
        version=version,
        system_vendor=system_vendor,
        system_product=system_product,
        scope=env_scope,
        sources=sources,
        unavailable_reason=unavailable_reason,
        notes=notes,
    )
