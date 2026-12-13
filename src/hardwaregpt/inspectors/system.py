"""System-wide hardware snapshot orchestrator (Phase 1 & Phase 2)."""

from __future__ import annotations

from datetime import datetime, timezone

from hardwaregpt.inspectors.bios import inspect_bios
from hardwaregpt.inspectors.cpu import inspect_cpu
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.gpu import inspect_gpu
from hardwaregpt.inspectors.lshw_common import collect_sanitized_lshw
from hardwaregpt.inspectors.memory import inspect_memory
from hardwaregpt.inspectors.memory_advanced import inspect_advanced_memory
from hardwaregpt.inspectors.motherboard import inspect_motherboard
from hardwaregpt.inspectors.storage import inspect_storage
from hardwaregpt.models import HardwareSnapshot
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader

PHASE2_WSL2_LIMITATIONS: tuple[str, ...] = (
    "WSL2 virtualized guest boundary: CPU count, RAM, swap, and block devices represent VM-allocated resources rather than guaranteed full physical laptop hardware.",
    "WSL2 GPU boundary: Microsoft Basic Render Driver (dxgkrnl) and /dev/dxg represent a GPU paravirtualization interface; physical GPU model and VRAM are only exposed if a supported host GPU bridge (such as nvidia-smi) is active.",
    "No SMBIOS/DMI firmware tables inside WSL2: /sys/class/dmi/id is absent and unprivileged dmidecode cannot read /dev/mem, so physical RAM slot details, motherboard, and BIOS metadata are reported as unavailable.",
    "No direct hardware sensor access inside WSL2: CPU/GPU temperatures, fan RPM, battery telemetry, and NVMe SMART attributes are not exposed to the WSL2 kernel.",
    "Windows host drives (/mnt/c, etc.) appear as 9P/drvfs network-style mounts rather than raw block devices.",
)


def collect_hardware_snapshot(
    runner: CommandRunner | None = None,
    *,
    path_reader: ApprovedPathReader | None = None,
) -> HardwareSnapshot:
    """Collect a full Phase 1 + Phase 2 read-only hardware snapshot (single lshw pass)."""
    active_runner = runner or CommandRunner()
    active_reader = path_reader or ApprovedPathReader()

    env = inspect_environment(active_runner)
    cpu = inspect_cpu(active_runner, environment=env)
    memory = inspect_memory(active_runner, environment=env)
    storage = inspect_storage(active_runner, environment=env)

    # Execute lshw at most once and share sanitized fields across Phase 2 inspectors.
    shared_lshw = collect_sanitized_lshw(active_runner)
    gpu = inspect_gpu(
        active_runner,
        environment=env,
        path_reader=active_reader,
        lshw_data=shared_lshw,
    )
    memory_hardware = inspect_advanced_memory(
        active_runner,
        environment=env,
        lshw_data=shared_lshw,
    )
    motherboard = inspect_motherboard(
        active_runner,
        environment=env,
        path_reader=active_reader,
        lshw_data=shared_lshw,
    )
    bios = inspect_bios(
        active_runner,
        environment=env,
        path_reader=active_reader,
        lshw_data=shared_lshw,
    )

    limitations = list(PHASE2_WSL2_LIMITATIONS) if env.is_wsl else [
        "Non-WSL Linux inspection runs unprivileged without sudo; physical RAM slots or DMI fields requiring /dev/mem may be unavailable if not exposed by sysfs.",
        "Read-only deterministic hardware inspection only (no LLM, RAG, or host-bridge integration in Phase 2).",
    ]

    return HardwareSnapshot(
        collected_at_utc=datetime.now(timezone.utc),
        environment=env,
        cpu=cpu,
        memory=memory,
        storage=storage,
        gpu=gpu,
        memory_hardware=memory_hardware,
        motherboard=motherboard,
        bios=bios,
        limitations=limitations,
    )
