"""Shared single-run sanitized lshw parser.

Raw lshw output may contain sensitive fields such as ``serial`` (system/board
serial numbers or MAC addresses) or ``uuid``. This module executes ``lshw_json``
at most once per request, keeps raw JSON strictly transient, and extracts only
explicitly approved, non-identifying fields.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from hardwaregpt.security.command_runner import CommandExecutionError, CommandRunner

_GENERIC_VIRTUAL_DESCRIPTIONS = {"motherboard", "system memory", "computer"}


@dataclass(frozen=True, slots=True)
class SanitizedLshwDisplay:
    """Approved display node fields from lshw."""

    product: str | None
    vendor: str | None
    description: str | None
    businfo: str | None
    driver: str | None


@dataclass(frozen=True, slots=True)
class SanitizedLshwMemoryBank:
    """Approved memory bank/slot fields from lshw."""

    slot: str | None
    description: str | None
    size_bytes: int | None
    clock_hz: int | None


@dataclass(frozen=True, slots=True)
class SanitizedLshwMemory:
    """Approved memory summary fields from lshw."""

    system_memory_bytes: int | None = None
    banks: tuple[SanitizedLshwMemoryBank, ...] = ()


@dataclass(frozen=True, slots=True)
class SanitizedLshwBoard:
    """Approved motherboard/system fields from lshw."""

    board_vendor: str | None = None
    board_product: str | None = None
    board_version: str | None = None
    system_vendor: str | None = None
    system_product: str | None = None


@dataclass(frozen=True, slots=True)
class SanitizedLshwFirmware:
    """Approved BIOS/firmware fields from lshw."""

    vendor: str | None = None
    version: str | None = None
    date: str | None = None


@dataclass(frozen=True, slots=True)
class SanitizedLshwData:
    """Sanitized subset of lshw output shared across Phase 2 inspectors."""

    available: bool
    unavailable_reason: str | None = None
    displays: tuple[SanitizedLshwDisplay, ...] = ()
    memory: SanitizedLshwMemory = field(default_factory=SanitizedLshwMemory)
    board: SanitizedLshwBoard = field(default_factory=SanitizedLshwBoard)
    firmware: SanitizedLshwFirmware = field(default_factory=SanitizedLshwFirmware)


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _iter_nodes(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_nodes(item)
    elif isinstance(payload, dict):
        yield payload
        children = payload.get("children")
        if isinstance(children, list):
            for child in children:
                yield from _iter_nodes(child)


def parse_lshw_sanitized(raw_json: str) -> SanitizedLshwData:
    """Parse lshw JSON transiently, extracting only approved non-sensitive fields."""
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return SanitizedLshwData(
            available=False,
            unavailable_reason=f"Malformed lshw JSON output ({exc.msg}).",
        )

    if not isinstance(parsed, (dict, list)):
        return SanitizedLshwData(
            available=False,
            unavailable_reason="Unexpected lshw JSON root structure.",
        )

    displays: list[SanitizedLshwDisplay] = []
    banks: list[SanitizedLshwMemoryBank] = []
    system_memory_bytes: int | None = None
    board = SanitizedLshwBoard()
    firmware = SanitizedLshwFirmware()

    system_vendor: str | None = None
    system_product: str | None = None
    board_vendor: str | None = None
    board_product: str | None = None
    board_version: str | None = None

    for node in _iter_nodes(parsed):
        node_class = _clean_str(node.get("class"))
        node_id = _clean_str(node.get("id")) or ""

        if node_class == "system":
            system_vendor = system_vendor or _clean_str(node.get("vendor"))
            system_product = system_product or _clean_str(node.get("product"))

        elif node_class == "bus" and (node_id == "core" or _clean_str(node.get("description")) == "Motherboard"):
            board_vendor = board_vendor or _clean_str(node.get("vendor"))
            board_product = board_product or _clean_str(node.get("product"))
            board_version = board_version or _clean_str(node.get("version"))

        elif node_class == "memory":
            if node_id == "firmware" or (_clean_str(node.get("description")) or "").upper() == "BIOS":
                firmware = SanitizedLshwFirmware(
                    vendor=_clean_str(node.get("vendor")),
                    version=_clean_str(node.get("version")),
                    date=_clean_str(node.get("date")),
                )
            elif node_id.startswith("bank") or _clean_str(node.get("slot")):
                size_val = _positive_int(node.get("size"))
                banks.append(
                    SanitizedLshwMemoryBank(
                        slot=_clean_str(node.get("slot")) or _clean_str(node_id),
                        description=_clean_str(node.get("description")),
                        size_bytes=size_val,
                        clock_hz=_positive_int(node.get("clock")),
                    )
                )
            elif node_id == "memory":
                system_memory_bytes = system_memory_bytes or _positive_int(node.get("size"))

        elif node_class == "display":
            config = node.get("configuration")
            driver = _clean_str(config.get("driver")) if isinstance(config, dict) else None
            displays.append(
                SanitizedLshwDisplay(
                    product=_clean_str(node.get("product")),
                    vendor=_clean_str(node.get("vendor")),
                    description=_clean_str(node.get("description")),
                    businfo=_clean_str(node.get("businfo")),
                    driver=driver,
                )
            )

    board = SanitizedLshwBoard(
        board_vendor=board_vendor,
        board_product=board_product,
        board_version=board_version,
        system_vendor=system_vendor,
        system_product=system_product,
    )

    return SanitizedLshwData(
        available=True,
        displays=tuple(displays),
        memory=SanitizedLshwMemory(
            system_memory_bytes=system_memory_bytes,
            banks=tuple(banks),
        ),
        board=board,
        firmware=firmware,
    )


def collect_sanitized_lshw(runner: CommandRunner | None = None) -> SanitizedLshwData:
    """Execute lshw once via CommandRunner and immediately sanitize output."""
    active_runner = runner or CommandRunner()
    try:
        result = active_runner.run("lshw_json")
    except CommandExecutionError as exc:
        return SanitizedLshwData(
            available=False,
            unavailable_reason=f"lshw execution unavailable: {exc}",
        )
    # Only pass stdout into transient parser; caller receives sanitized subset only.
    return parse_lshw_sanitized(result.stdout)
