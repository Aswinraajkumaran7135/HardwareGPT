"""Standardized unit conversions for HardwareGPT Phase 4.

Design invariants:
- Rejects booleans, NaN, Infinity, malformed strings, negatives (where invalid),
  and excessively large integers (> MAX_SAFE_NUMERIC_INT) to prevent resource exhaustion.
- Uses ``decimal.Decimal`` with ``ROUND_HALF_UP`` so intermediate calculations
  are never rounded before unit division.
- Clearly separates binary IEC units (powers of 1024: KiB, MiB, GiB, TiB) from
  decimal SI units (powers of 1000: KB, MB, GB, TB).
- Clearly separates clock frequencies (Hz, MHz, GHz) from memory transfer rates (MT/s).
- Never silently clamps inconsistent utilization values (e.g., used > total).
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

MAX_SAFE_NUMERIC_INT: int = 10**18  # 1,000,000 TB / 1 Exabyte / 10^18 Hz
DEFAULT_ROUND_PLACES: int = 2

_SIZE_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(B|KB|KiB|MB|MiB|GB|GiB|TB|TiB)$", re.IGNORECASE)
_FREQ_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(Hz|kHz|MHz|GHz)$", re.IGNORECASE)
_MTS_RE = re.compile(r"^([+-]?\d+)\s*MT/s$", re.IGNORECASE)

PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {"unknown", "not specified", "none", "no dimm", "empty", "<out of spec>", "n/a"}
)

SIZE_UNIT_MULTIPLIERS: dict[str, int] = {
    "b": 1,
    "kb": 1000,
    "kib": 1024,
    "mb": 1000**2,
    "mib": 1024**2,
    "gb": 1000**3,
    "gib": 1024**3,
    "tb": 1000**4,
    "tib": 1024**4,
}

# dmidecode reports "MB"/"GB"/"KB" using IEC binary multiples (1024^k) historically.
DMI_BINARY_MULTIPLIERS: dict[str, int] = {
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
    "tb": 1024**4,
    "tib": 1024**4,
}

FREQ_UNIT_MULTIPLIERS: dict[str, int] = {
    "hz": 1,
    "khz": 1000,
    "mhz": 1000**2,
    "ghz": 1000**3,
}


class NormalizedByteSize(BaseModel):
    """Exact byte quantity paired with binary (1024^k) and decimal (1000^k) representations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_bytes: int = Field(ge=0, le=MAX_SAFE_NUMERIC_INT)
    binary_kib: float = Field(ge=0.0)
    binary_mib: float = Field(ge=0.0)
    binary_gib: float = Field(ge=0.0)
    binary_tib: float = Field(ge=0.0)
    decimal_kb: float = Field(ge=0.0)
    decimal_mb: float = Field(ge=0.0)
    decimal_gb: float = Field(ge=0.0)
    decimal_tb: float = Field(ge=0.0)
    preferred_binary_display: str
    preferred_decimal_display: str


class NormalizedFrequency(BaseModel):
    """Clock frequency strictly separate from DDR transfer rates (MT/s)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hz: int = Field(ge=0, le=MAX_SAFE_NUMERIC_INT)
    mhz: float = Field(ge=0.0)
    ghz: float = Field(ge=0.0)


class NormalizedTransferRate(BaseModel):
    """Memory transfer rate explicitly in MT/s (never converted from MHz)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mts: int = Field(gt=0, le=MAX_SAFE_NUMERIC_INT)


class UtilizationMetric(BaseModel):
    """Utilization ratio and percentage with explicit consistency validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    used_bytes: int | None = Field(default=None, ge=0)
    total_bytes: int | None = Field(default=None, ge=0)
    ratio: float | None = Field(default=None, ge=0.0)
    percent: float | None = Field(default=None, ge=0.0)
    is_consistent: bool = True
    inconsistency_note: str | None = None


def validate_strict_non_negative_int(
    value: Any,
    *,
    field_name: str = "value",
    max_value: int = MAX_SAFE_NUMERIC_INT,
) -> int:
    """Validate an integer >= 0, rejecting bool, float, NaN, Inf, negatives, and huge ints."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{field_name} cannot be NaN or Infinity.")
        raise ValueError(f"{field_name} must be an exact integer, not float.")
    if not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{field_name} cannot be negative: {value}.")
    if value > max_value:
        raise ValueError(f"{field_name} exceeds maximum safe bound ({max_value}).")
    return value


def validate_strict_number(
    value: Any,
    *,
    field_name: str = "value",
    allow_zero: bool = True,
    max_value: int = MAX_SAFE_NUMERIC_INT,
) -> Decimal:
    """Validate finite non-negative int/float/Decimal/numeric string into Decimal."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{field_name} cannot be NaN or Infinity.")
        dec = Decimal(str(value))
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{field_name} must be finite.")
        dec = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in PLACEHOLDER_STRINGS:
            raise ValueError(f"{field_name} is empty or placeholder.")
        try:
            dec = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Malformed numeric string for {field_name}: {value!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"{field_name} cannot be NaN or Infinity.")
    else:
        raise ValueError(f"Unsupported numeric type for {field_name}: {type(value).__name__}.")

    if dec < 0 or (not allow_zero and dec == 0):
        raise ValueError(f"{field_name} out of range: {dec}.")
    if dec > Decimal(max_value):
        raise ValueError(f"{field_name} exceeds maximum safe bound ({max_value}).")
    return dec


def round_decimal(value: Decimal, places: int = DEFAULT_ROUND_PLACES) -> float:
    """Deterministically round a Decimal using ROUND_HALF_UP for display."""
    if places < 0 or places > 8:
        raise ValueError(f"places must be in [0, 8], got {places}")
    quant = Decimal("1") if places == 0 else Decimal("1." + ("0" * places))
    return float(value.quantize(quant, rounding=ROUND_HALF_UP))


def convert_bytes(
    raw_bytes: int,
    *,
    places: int = DEFAULT_ROUND_PLACES,
) -> NormalizedByteSize:
    """Convert an exact non-negative byte integer to binary (1024^k) and decimal (1000^k) units."""
    exact = validate_strict_non_negative_int(raw_bytes, field_name="raw_bytes")
    dec = Decimal(exact)

    kib = round_decimal(dec / Decimal(1024), places)
    mib = round_decimal(dec / Decimal(1024**2), places)
    gib = round_decimal(dec / Decimal(1024**3), places)
    tib = round_decimal(dec / Decimal(1024**4), places)

    kb = round_decimal(dec / Decimal(1000), places)
    mb = round_decimal(dec / Decimal(1000**2), places)
    gb = round_decimal(dec / Decimal(1000**3), places)
    tb = round_decimal(dec / Decimal(1000**4), places)

    if exact >= 1024**4:
        bin_disp = f"{tib:.{places}f} TiB"
    elif exact >= 1024**3:
        bin_disp = f"{gib:.{places}f} GiB"
    elif exact >= 1024**2:
        bin_disp = f"{mib:.{places}f} MiB"
    elif exact >= 1024:
        bin_disp = f"{kib:.{places}f} KiB"
    else:
        bin_disp = f"{exact} B"

    if exact >= 1000**4:
        dec_disp = f"{tb:.{places}f} TB"
    elif exact >= 1000**3:
        dec_disp = f"{gb:.{places}f} GB"
    elif exact >= 1000**2:
        dec_disp = f"{mb:.{places}f} MB"
    elif exact >= 1000:
        dec_disp = f"{kb:.{places}f} KB"
    else:
        dec_disp = f"{exact} B"

    return NormalizedByteSize(
        raw_bytes=exact,
        binary_kib=kib,
        binary_mib=mib,
        binary_gib=gib,
        binary_tib=tib,
        decimal_kb=kb,
        decimal_mb=mb,
        decimal_gb=gb,
        decimal_tb=tb,
        preferred_binary_display=bin_disp,
        preferred_decimal_display=dec_disp,
    )


def convert_mib_to_bytes(mib_value: Any) -> int:
    """Convert source-reported MiB (e.g. NVIDIA nvidia-smi memory.total) to exact integer bytes."""
    dec_mib = validate_strict_number(
        mib_value,
        field_name="vram_mib",
        allow_zero=False,
        max_value=MAX_SAFE_NUMERIC_INT // (1024**2),
    )
    byte_dec = (dec_mib * Decimal(1024**2)).to_integral_value(rounding=ROUND_HALF_UP)
    return validate_strict_non_negative_int(int(byte_dec), field_name="vram_bytes")


def parse_size_string_to_bytes(
    raw: str | None,
    *,
    dmi_binary_convention: bool = False,
) -> int | None:
    """Parse human-readable size strings safely into exact integer bytes, or None."""
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped or stripped.lower() in PLACEHOLDER_STRINGS or stripped.lower().startswith("no module"):
        return None
    match = _SIZE_RE.match(stripped)
    if not match:
        return None
    num_dec = validate_strict_number(match.group(1), field_name="size", allow_zero=False)
    unit_key = match.group(2).lower()
    table = DMI_BINARY_MULTIPLIERS if dmi_binary_convention else SIZE_UNIT_MULTIPLIERS
    multiplier = table[unit_key]
    total_dec = (num_dec * Decimal(multiplier)).to_integral_value(rounding=ROUND_HALF_UP)
    if total_dec <= 0 or total_dec > Decimal(MAX_SAFE_NUMERIC_INT):
        return None
    return int(total_dec)


def convert_frequency_hz(
    raw_hz: Any,
    *,
    places: int = DEFAULT_ROUND_PLACES,
) -> NormalizedFrequency:
    """Convert an exact Hz value to Hz, MHz, and GHz without confusing MT/s."""
    dec_hz = validate_strict_number(raw_hz, field_name="frequency_hz", allow_zero=True)
    hz_int = int(dec_hz.to_integral_value(rounding=ROUND_HALF_UP))
    mhz = round_decimal(dec_hz / Decimal(1000**2), places)
    ghz = round_decimal(dec_hz / Decimal(1000**3), places=3 if places < 3 else places)
    return NormalizedFrequency(hz=hz_int, mhz=mhz, ghz=ghz)


def parse_frequency_to_normalized(
    raw: str | int | float | None,
    *,
    default_unit: str = "Hz",
    places: int = DEFAULT_ROUND_PLACES,
) -> NormalizedFrequency | None:
    """Parse explicit frequency input (Hz/kHz/MHz/GHz); rejects MT/s."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        dec_val = validate_strict_number(raw, field_name="frequency", allow_zero=False)
        mult = FREQ_UNIT_MULTIPLIERS[default_unit.lower()]
        hz_val = (dec_val * Decimal(mult)).to_integral_value(rounding=ROUND_HALF_UP)
        if hz_val > Decimal(MAX_SAFE_NUMERIC_INT):
            raise ValueError("Frequency exceeds maximum safe bound.")
        return convert_frequency_hz(int(hz_val), places=places)

    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.lower() in PLACEHOLDER_STRINGS:
            return None
        if "mt/s" in stripped.lower():
            raise ValueError("Cannot parse MT/s transfer rate as clock frequency.")
        match = _FREQ_RE.match(stripped)
        if not match:
            # Bare numeric string using explicit default_unit.
            dec_val = validate_strict_number(stripped, field_name="frequency", allow_zero=False)
            mult = FREQ_UNIT_MULTIPLIERS[default_unit.lower()]
            hz_val = (dec_val * Decimal(mult)).to_integral_value(rounding=ROUND_HALF_UP)
            return convert_frequency_hz(int(hz_val), places=places)
        dec_val = validate_strict_number(match.group(1), field_name="frequency", allow_zero=False)
        mult = FREQ_UNIT_MULTIPLIERS[match.group(2).lower()]
        hz_val = (dec_val * Decimal(mult)).to_integral_value(rounding=ROUND_HALF_UP)
        return convert_frequency_hz(int(hz_val), places=places)

    return None


def parse_transfer_rate_mts(raw: str | int | None) -> NormalizedTransferRate | None:
    """Parse explicit MT/s memory transfer rate; never accepts MHz without MT/s evidence."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        val = validate_strict_non_negative_int(raw, field_name="transfer_rate_mts")
        return NormalizedTransferRate(mts=val) if val > 0 else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.lower() in PLACEHOLDER_STRINGS:
            return None
        match = _MTS_RE.match(stripped)
        if not match:
            return None
        val = validate_strict_non_negative_int(int(match.group(1)), field_name="transfer_rate_mts")
        return NormalizedTransferRate(mts=val) if val > 0 else None
    return None


def compute_utilization(
    used_bytes: int | None,
    total_bytes: int | None,
    *,
    places: int = DEFAULT_ROUND_PLACES,
) -> UtilizationMetric:
    """Compute ratio and percentage without rounding before division or clamping bad inputs."""
    if used_bytes is None or total_bytes is None:
        return UtilizationMetric(
            used_bytes=used_bytes,
            total_bytes=total_bytes,
            ratio=None,
            percent=None,
            is_consistent=True,
        )

    used_int = validate_strict_non_negative_int(used_bytes, field_name="used_bytes")
    total_int = validate_strict_non_negative_int(total_bytes, field_name="total_bytes")

    if total_int == 0:
        return UtilizationMetric(
            used_bytes=used_int,
            total_bytes=total_int,
            ratio=None,
            percent=None,
            is_consistent=(used_int == 0),
            inconsistency_note=(
                "Total bytes is zero while used bytes is non-zero."
                if used_int > 0
                else "Total bytes is zero; utilization ratio is undefined."
            ),
        )

    if used_int > total_int:
        return UtilizationMetric(
            used_bytes=used_int,
            total_bytes=total_int,
            ratio=None,
            percent=None,
            is_consistent=False,
            inconsistency_note=(
                f"Inconsistent memory/storage telemetry: used_bytes ({used_int}) "
                f"exceeds total_bytes ({total_int})."
            ),
        )

    ratio_dec = Decimal(used_int) / Decimal(total_int)
    percent_dec = ratio_dec * Decimal(100)
    return UtilizationMetric(
        used_bytes=used_int,
        total_bytes=total_int,
        ratio=round_decimal(ratio_dec, places=4),
        percent=round_decimal(percent_dec, places=places),
        is_consistent=True,
    )
