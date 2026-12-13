"""Hardware inspection modules for HardwareGPT."""

from hardwaregpt.inspectors.cpu import inspect_cpu
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.memory import inspect_memory
from hardwaregpt.inspectors.storage import inspect_storage
from hardwaregpt.inspectors.system import collect_hardware_snapshot

__all__ = [
    "collect_hardware_snapshot",
    "inspect_cpu",
    "inspect_environment",
    "inspect_memory",
    "inspect_storage",
]
