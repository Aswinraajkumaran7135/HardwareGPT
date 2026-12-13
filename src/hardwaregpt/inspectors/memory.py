"""Memory and swap telemetry inspector."""

from __future__ import annotations

from hardwaregpt.models import EnvironmentInfo, HardwareScope, MemoryInfo
from hardwaregpt.security.command_runner import CommandRunner


def parse_free_bytes(
    raw_output: str,
    *,
    environment: EnvironmentInfo | None = None,
) -> MemoryInfo:
    """Parse `free -b` output (under LC_ALL=C) into a MemoryInfo model."""
    mem_values: list[int] | None = None
    swap_values: list[int] | None = None

    for raw_line in raw_output.splitlines():
        line = raw_line.strip()
        if line.startswith("Mem:"):
            mem_values = [int(tok) for tok in line.split()[1:]]
        elif line.startswith("Swap:"):
            swap_values = [int(tok) for tok in line.split()[1:]]

    if mem_values is None or len(mem_values) < 6:
        raise ValueError(f"Unexpected `free -b` Mem row format: {raw_output!r}")

    if swap_values is None or len(swap_values) < 3:
        swap_total, swap_used, swap_free = 0, 0, 0
    else:
        swap_total, swap_used, swap_free = swap_values[0], swap_values[1], swap_values[2]

    scope: HardwareScope = (
        environment.scope if environment is not None else "unknown"
    )

    notes: list[str] = []
    if scope == "wsl_virtual_guest":
        notes.append(
            "Memory and swap totals represent the WSL2 utility VM allocation "
            "(configured by WSL defaults or .wslconfig), NOT necessarily total physical laptop RAM."
        )

    return MemoryInfo(
        total_bytes=mem_values[0],
        used_bytes=mem_values[1],
        free_bytes=mem_values[2],
        shared_bytes=mem_values[3],
        buffers_cached_bytes=mem_values[4],
        available_bytes=mem_values[5],
        swap_total_bytes=swap_total,
        swap_used_bytes=swap_used,
        swap_free_bytes=swap_free,
        scope=scope,
        notes=notes,
    )


def inspect_memory(
    runner: CommandRunner | None = None,
    *,
    environment: EnvironmentInfo | None = None,
) -> MemoryInfo:
    """Inspect memory and swap usage via allow-listed `free -b`."""
    active_runner = runner or CommandRunner()
    result = active_runner.run("free_bytes")
    return parse_free_bytes(result.stdout, environment=environment)
