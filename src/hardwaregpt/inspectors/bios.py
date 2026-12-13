"""System BIOS/UEFI vendor, version, and release date inspector."""

from __future__ import annotations

from hardwaregpt.inspectors.lshw_common import SanitizedLshwData, collect_sanitized_lshw
from hardwaregpt.models import BiosInfo, EnvironmentInfo, HardwareScope
from hardwaregpt.security.command_runner import (
    CommandExecutionError,
    CommandRunner,
    CommandSecurityError,
)
from hardwaregpt.security.path_reader import ApprovedPathReader


def _clean_bios_field(value: str | None) -> str | None:
    if not value:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() in {"not specified", "none", "unknown"}:
        return None
    return stripped


def parse_dmidecode_bios(raw_output: str) -> tuple[str | None, str | None, str | None]:
    """Extract (vendor, version, release_date) from `dmidecode -t bios`."""
    vendor: str | None = None
    version: str | None = None
    release_date: str | None = None
    in_bios = False

    for line in raw_output.splitlines():
        stripped = line.strip()
        if stripped == "BIOS Information":
            in_bios = True
            continue
        if not stripped:
            if in_bios:
                break
            continue
        if in_bios and ":" in stripped:
            key, val = stripped.split(":", 1)
            k = key.strip()
            if k == "Vendor":
                vendor = _clean_bios_field(val)
            elif k == "Version":
                version = _clean_bios_field(val)
            elif k == "Release Date":
                release_date = _clean_bios_field(val)
    return vendor, version, release_date


def inspect_bios(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
    path_reader: ApprovedPathReader | None = None,
    lshw_data: SanitizedLshwData | None = None,
) -> BiosInfo:
    """Inspect BIOS manufacturer, version, and release date from approved sources."""
    active_runner = runner or CommandRunner()
    active_reader = path_reader or ApprovedPathReader()
    is_wsl = environment.is_wsl if environment is not None else False
    env_scope: HardwareScope = environment.scope if environment is not None else "unknown"

    sources: list[str] = []
    notes: list[str] = []

    vendor = _clean_bios_field(active_reader.read_text("dmi_bios_vendor").value)
    version = _clean_bios_field(active_reader.read_text("dmi_bios_version").value)
    release_date = _clean_bios_field(active_reader.read_text("dmi_bios_date").value)

    if any((vendor, version, release_date)):
        sources.append("sysfs_dmi")

    shared_lshw = lshw_data if lshw_data is not None else collect_sanitized_lshw(active_runner)
    if shared_lshw.available:
        fw = shared_lshw.firmware
        used_lshw = False
        if not vendor and _clean_bios_field(fw.vendor):
            vendor = _clean_bios_field(fw.vendor)
            used_lshw = True
        if not version and _clean_bios_field(fw.version):
            version = _clean_bios_field(fw.version)
            used_lshw = True
        if not release_date and _clean_bios_field(fw.date):
            release_date = _clean_bios_field(fw.date)
            used_lshw = True
        if used_lshw:
            sources.append("lshw")

    if (not vendor or not version or not release_date) and active_runner.is_available("dmidecode_bios"):
        try:
            dmi_res = active_runner.run("dmidecode_bios")
            dmi_vendor, dmi_ver, dmi_date = parse_dmidecode_bios(dmi_res.stdout)
            if dmi_vendor or dmi_ver or dmi_date:
                vendor = vendor or dmi_vendor
                version = version or dmi_ver
                release_date = release_date or dmi_date
                sources.append("dmidecode")
        except (CommandExecutionError, CommandSecurityError) as exc:
            notes.append(f"dmidecode BIOS query inaccessible: {exc}")

    if vendor and version and release_date:
        status = "available"
        unavailable_reason = None
    elif any((vendor, version, release_date)):
        status = "partial"
        unavailable_reason = "Partial BIOS metadata exposed; remaining fields unavailable."
    else:
        status = "unavailable"
        if is_wsl:
            unavailable_reason = (
                "BIOS vendor, version, and release date are not exposed inside WSL2 "
                "(/sys/class/dmi/id is absent and dmidecode cannot read /dev/mem unprivileged)."
            )
        else:
            unavailable_reason = (
                "BIOS vendor, version, and release date unavailable from /sys/class/dmi/id, lshw, or dmidecode."
            )

    return BiosInfo(
        status=status,
        vendor=vendor,
        version=version,
        release_date=release_date,
        scope=env_scope,
        sources=sources,
        unavailable_reason=unavailable_reason,
        notes=notes,
    )
