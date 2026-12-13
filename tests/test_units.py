"""Unit tests for Phase 4 standardized unit conversions and numeric safety."""

from __future__ import annotations

import math

import pytest

from hardwaregpt.normalization.units import (
    MAX_SAFE_NUMERIC_INT,
    compute_utilization,
    convert_bytes,
    convert_frequency_hz,
    convert_mib_to_bytes,
    parse_frequency_to_normalized,
    parse_size_string_to_bytes,
    parse_transfer_rate_mts,
    validate_strict_non_negative_int,
    validate_strict_number,
)


def test_binary_vs_decimal_byte_conversions_and_rounding() -> None:
    # 8,154,517,504 B (exact WSL2 MemTotal observed earlier)
    res = convert_bytes(8_154_517_504)
    assert res.raw_bytes == 8_154_517_504
    assert res.binary_gib == 7.59
    assert res.decimal_gb == 8.15
    assert res.preferred_binary_display == "7.59 GiB"
    assert res.preferred_decimal_display == "8.15 GB"

    # Exact 1 TiB vs 1 TB distinction
    tib = convert_bytes(1024**4)
    assert tib.binary_tib == 1.0
    assert tib.decimal_tb == 1.1

    # Zero bytes
    zero = convert_bytes(0)
    assert zero.raw_bytes == 0
    assert zero.binary_gib == 0.0
    assert zero.preferred_binary_display == "0 B"


def test_nvidia_mib_conversion_and_size_string_parsing() -> None:
    assert convert_mib_to_bytes(8188) == 8188 * 1024 * 1024
    assert parse_size_string_to_bytes("16 GB", dmi_binary_convention=True) == 16 * (1024**3)
    assert parse_size_string_to_bytes("16 GB", dmi_binary_convention=False) == 16 * (1000**3)
    assert parse_size_string_to_bytes("No Module Installed") is None
    assert parse_size_string_to_bytes("Unknown") is None


def test_frequency_vs_transfer_rate_strictly_separated() -> None:
    freq = convert_frequency_hz(1_100_000_000)
    assert freq.hz == 1_100_000_000
    assert freq.mhz == 1100.0
    assert freq.ghz == 1.1

    parsed_mhz = parse_frequency_to_normalized("2400 MHz")
    assert parsed_mhz is not None and parsed_mhz.ghz == 2.4

    # Must NOT accept MT/s as clock frequency
    with pytest.raises(ValueError, match="MT/s"):
        parse_frequency_to_normalized("3200 MT/s")

    # Must NOT convert MHz into MT/s without explicit MT/s evidence
    assert parse_transfer_rate_mts("3200 MT/s") is not None
    assert parse_transfer_rate_mts("3200 MHz") is None
    assert parse_transfer_rate_mts(None) is None
    assert parse_transfer_rate_mts(True) is None


@pytest.mark.parametrize(
    "bad_val",
    [
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        -1,
        1.5,
        MAX_SAFE_NUMERIC_INT + 1,
        "not_a_number",
    ],
)
def test_invalid_and_extreme_numeric_inputs_rejected(bad_val: object) -> None:
    with pytest.raises(ValueError):
        validate_strict_non_negative_int(bad_val)


@pytest.mark.parametrize(
    "bad_num",
    [
        True,
        math.nan,
        math.inf,
        -math.inf,
        "NaN",
        "Infinity",
        "-5",
        "abc",
        str(MAX_SAFE_NUMERIC_INT + 100),
    ],
)
def test_validate_strict_number_rejects_bad_inputs(bad_num: object) -> None:
    with pytest.raises(ValueError):
        validate_strict_number(bad_num)


def test_utilization_never_clamps_inconsistent_values() -> None:
    ok = compute_utilization(250, 1000)
    assert ok.is_consistent is True
    assert ok.ratio == 0.25
    assert ok.percent == 25.0

    # Inconsistent used > total must NOT clamp to 100%
    inconsistent = compute_utilization(1500, 1000)
    assert inconsistent.is_consistent is False
    assert inconsistent.ratio is None
    assert inconsistent.percent is None
    assert "exceeds total_bytes" in (inconsistent.inconsistency_note or "")

    # Missing inputs remain None
    missing = compute_utilization(None, 1000)
    assert missing.ratio is None and missing.percent is None and missing.is_consistent is True
