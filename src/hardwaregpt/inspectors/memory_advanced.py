"""Advanced physical RAM slot, type, speed, and capacity inspector."""

from __future__ import annotations

import re

from hardwaregpt.inspectors.lshw_common import SanitizedLshwData, collect_sanitized_lshw
from hardwaregpt.models import (
    AdvancedMemoryInfo,
    EnvironmentInfo,
    HardwareScope,
    MemoryModuleInfo,
)
from hardwaregpt.security.command_runner import (
    CommandExecutionError,
    CommandRunner,
    CommandSecurityError,
)

_SIZE_RE = re.compile(r"^(\d+)\s*(B|KB|KiB|MB|MiB|GB|GiB|TB|TiB)$", re.IGNORECASE)
_SPEED_RE = re.compile(r"^(\d+)\s*(MT/s|MHz)$", re.IGNORECASE)
_PLACEHOLDER_VALUES = {"unknown", "not specified", "none", "no dimm", "empty", "<out of spec>"}

_SIZE_MULTIPLIERS: dict[str, int] = {
    "b": 1,
    "kb": 1000,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
    "tb": 1024**4,
    "tib": 1024**4,
}


def _parse_size_to_bytes(raw: str | None) -> int | None:
    if not raw:
        return None
    stripped = raw.strip()
    if stripped.lower().startswith("no module"):
        return None
    match = _SIZE_RE.match(stripped)
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2).lower()
    if amount <= 0:
        return None
    return amount * _SIZE_MULTIPLIERS[unit]


def _parse_speed_mts(raw: str | None) -> int | None:
    if not raw:
        return None
    stripped = raw.strip()
    if stripped.lower() in _PLACEHOLDER_VALUES:
        return None
    match = _SPEED_RE.match(stripped)
    if not match:
        return None
    val = int(match.group(1))
    return val if val > 0 else None


def _clean_optional_str(raw: str | None) -> str | None:
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped or stripped.lower() in _PLACEHOLDER_VALUES:
        return None
    return stripped


def parse_dmidecode_memory(raw_output: str) -> tuple[int | None, int | None, list[MemoryModuleInfo]]:
    """Parse `dmidecode -t memory` transiently without retaining serials or asset tags."""
    max_capacity_bytes: int | None = None
    slots_total: int | None = None
    modules: list[MemoryModuleInfo] = []

    current_section: str | None = None
    current_fields: dict[str, str] = {}

    def _flush_section() -> None:
        nonlocal max_capacity_bytes, slots_total
        if current_section == "Physical Memory Array":
            if max_capacity_bytes is None:
                max_capacity_bytes = _parse_size_to_bytes(current_fields.get("Maximum Capacity"))
            if slots_total is None:
                raw_count = current_fields.get("Number Of Devices")
                if raw_count and raw_count.isdigit() and int(raw_count) > 0:
                    slots_total = int(raw_count)
        elif current_section == "Memory Device":
            raw_size = current_fields.get("Size", "")
            size_bytes = _parse_size_to_bytes(raw_size)
            populated = False if raw_size.strip().lower().startswith("no module") else (size_bytes is not None)
            modules.append(
                MemoryModuleInfo(
                    slot=_clean_optional_str(current_fields.get("Locator")),
                    bank_locator=_clean_optional_str(current_fields.get("Bank Locator")),
                    size_bytes=size_bytes,
                    memory_type=_clean_optional_str(current_fields.get("Type")),
                    speed_mts=_parse_speed_mts(current_fields.get("Speed")),
                    configured_speed_mts=_parse_speed_mts(
                        current_fields.get("Configured Memory Speed")
                        or current_fields.get("Configured Clock Speed")
                    ),
                    form_factor=_clean_optional_str(current_fields.get("Form Factor")),
                    manufacturer=_clean_optional_str(current_fields.get("Manufacturer")),
                    populated=populated,
                )
            )

    for line in raw_output.splitlines():
        stripped = line.strip()
        if not stripped:
            _flush_section()
            current_section = None
            current_fields = {}
            continue
        if stripped.startswith("Handle "):
            _flush_section()
            current_section = None
            current_fields = {}
            continue
        if current_section is None and ":" not in stripped:
            current_section = stripped
            continue
        if ":" in stripped and current_section in ("Physical Memory Array", "Memory Device"):
            key, val = stripped.split(":", 1)
            k_clean = key.strip()
            # Explicitly ignore serial numbers, asset tags, part numbers, and UUIDs.
            if k_clean in {
                "Maximum Capacity",
                "Number Of Devices",
                "Locator",
                "Bank Locator",
                "Size",
                "Type",
                "Speed",
                "Configured Memory Speed",
                "Configured Clock Speed",
                "Form Factor",
                "Manufacturer",
            }:
                current_fields[k_clean] = val.strip()

    _flush_section()
    return max_capacity_bytes, slots_total, modules


def inspect_advanced_memory(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
    lshw_data: SanitizedLshwData | None = None,
) -> AdvancedMemoryInfo:
    """Inspect physical RAM slots, type, speed, and max capacity when exposed."""
    active_runner = runner or CommandRunner()
    is_wsl = environment.is_wsl if environment is not None else False
    env_scope: HardwareScope = environment.scope if environment is not None else "unknown"

    sources: list[str] = []
    notes: list[str] = []

    # 1. Try dmidecode_memory only when binary is available (may still fail unprivileged).
    dmi_error_note: str | None = None
    if active_runner.is_available("dmidecode_memory"):
        try:
            dmi_res = active_runner.run("dmidecode_memory")
            max_cap, slots_total, modules = parse_dmidecode_memory(dmi_res.stdout)
            if modules or max_cap is not None or slots_total is not None:
                sources.append("dmidecode")
                populated_count = sum(1 for mod in modules if mod.populated) if modules else None
                effective_slots = slots_total if slots_total is not None else (len(modules) or None)
                status = (
                    "available"
                    if (modules and max_cap is not None and any(m.memory_type for m in modules))
                    else "partial"
                )
                return AdvancedMemoryInfo(
                    status=status,
                    slots_total=effective_slots,
                    slots_populated=populated_count,
                    max_capacity_bytes=max_cap,
                    modules=modules,
                    scope=env_scope,
                    sources=sources,
                    notes=notes,
                )
        except (CommandExecutionError, CommandSecurityError) as exc:
            dmi_error_note = f"dmidecode memory table inaccessible without elevated privileges ({exc})."
            notes.append(dmi_error_note)

    # 2. Fallback to sanitized shared lshw memory banks (note: aggregate 'System memory' alone is NOT slot data).
    shared_lshw = lshw_data if lshw_data is not None else collect_sanitized_lshw(active_runner)
    if shared_lshw.available and shared_lshw.memory.banks:
        sources.append("lshw")
        modules_from_lshw: list[MemoryModuleInfo] = []
        for bank in shared_lshw.memory.banks:
            speed_mts = int(bank.clock_hz / 1_000_000) if bank.clock_hz and bank.clock_hz >= 1_000_000 else None
            mem_type: str | None = None
            if bank.description:
                for token in ("DDR5", "DDR4", "DDR3", "LPDDR5", "LPDDR4"):
                    if token in bank.description.upper():
                        mem_type = token
                        break
            modules_from_lshw.append(
                MemoryModuleInfo(
                    slot=bank.slot,
                    size_bytes=bank.size_bytes,
                    memory_type=mem_type,
                    speed_mts=speed_mts,
                    populated=bank.size_bytes is not None,
                )
            )
        populated = sum(1 for mod in modules_from_lshw if mod.populated)
        notes.append(
            "Maximum RAM capacity and full SMBIOS memory attributes require dmidecode access; "
            "values below reflect unprivileged lshw memory bank nodes only."
        )
        return AdvancedMemoryInfo(
            status="partial",
            slots_total=len(modules_from_lshw),
            slots_populated=populated,
            max_capacity_bytes=None,
            modules=modules_from_lshw,
            scope=env_scope,
            sources=sources,
            unavailable_reason="Maximum RAM capacity not exposed without SMBIOS memory array access.",
            notes=notes,
        )

    if is_wsl:
        reason = (
            "Physical RAM slots, DIMM memory type, speed, and maximum capacity are not exposed "
            "inside WSL2 (SMBIOS/DMI tables are absent and /dev/mem cannot be read unprivileged)."
        )
    else:
        reason = (
            dmi_error_note
            or "Physical RAM slot, type, speed, and maximum capacity metadata are unavailable unprivileged."
        )

    return AdvancedMemoryInfo(
        status="unavailable",
        slots_total=None,
        slots_populated=None,
        max_capacity_bytes=None,
        modules=[],
        scope=env_scope,
        sources=sources,
        unavailable_reason=reason,
        notes=notes,
    )
