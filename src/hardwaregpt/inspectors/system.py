"""System-wide Phase 1 snapshot orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone

from hardwaregpt.inspectors.cpu import inspect_cpu
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.memory import inspect_memory
from hardwaregpt.inspectors.storage import inspect_storage
from hardwaregpt.models import HardwareSnapshot
from hardwaregpt.security.command_runner import CommandRunner

PHASE1_WSL2_LIMITATIONS: tuple[str, ...] = (
    "WSL2 virtualized guest boundary: CPU count, RAM, swap, and block devices represent VM-allocated resources rather than guaranteed full physical laptop hardware.",
    "No direct hardware sensor access inside WSL2: CPU/GPU temperatures, fan RPM, battery telemetry, and NVMe SMART attributes are not exposed to the WSL2 kernel.",
    "Windows host drives (/mnt/c, etc.) appear as 9P/drvfs network-style mounts rather than raw block devices.",
    "Phase 1 scope: read-only deterministic inspection only (no GPU/PCIe probing, no sudo/privileged commands, and no LLM/RAG integration yet).",
)


def collect_hardware_snapshot(
    runner: CommandRunner | None = None,
) -> HardwareSnapshot:
    """Collect a full Phase 1 read-only hardware snapshot."""
    active_runner = runner or CommandRunner()
    env = inspect_environment(active_runner)
    cpu = inspect_cpu(active_runner, environment=env)
    memory = inspect_memory(active_runner, environment=env)
    storage = inspect_storage(active_runner, environment=env)

    limitations = list(PHASE1_WSL2_LIMITATIONS) if env.is_wsl else [
        "Phase 1 scope: read-only deterministic CPU, memory, and storage inspection only (no GPU/PCIe probing or LLM integration yet).",
    ]

    return HardwareSnapshot(
        collected_at_utc=datetime.now(timezone.utc),
        environment=env,
        cpu=cpu,
        memory=memory,
        storage=storage,
        limitations=limitations,
    )
