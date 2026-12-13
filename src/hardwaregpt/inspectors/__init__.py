"""Hardware inspection modules for HardwareGPT."""

from hardwaregpt.inspectors.bios import inspect_bios
from hardwaregpt.inspectors.cpu import inspect_cpu
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.gpu import inspect_gpu
from hardwaregpt.inspectors.memory import inspect_memory
from hardwaregpt.inspectors.memory_advanced import inspect_advanced_memory
from hardwaregpt.inspectors.motherboard import inspect_motherboard
from hardwaregpt.inspectors.storage import inspect_storage
from hardwaregpt.inspectors.system import collect_hardware_snapshot

__all__ = [
    "collect_hardware_snapshot",
    "inspect_advanced_memory",
    "inspect_bios",
    "inspect_cpu",
    "inspect_environment",
    "inspect_gpu",
    "inspect_memory",
    "inspect_motherboard",
    "inspect_storage",
]
