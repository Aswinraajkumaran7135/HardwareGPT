"""Security primitives for HardwareGPT."""

from hardwaregpt.security.command_runner import (
    ALLOWED_COMMANDS,
    EXPLICITLY_APPROVED_EXECUTABLES,
    OPTIONAL_COMMANDS,
    CommandExecutionError,
    CommandOutputLimitError,
    CommandRunner,
    CommandSecurityError,
    CommandSpec,
    CommandTimeoutError,
    CommandUnavailableError,
    validate_command_spec,
)
from hardwaregpt.security.path_reader import (
    APPROVED_HARDWARE_PATHS,
    ApprovedPathReader,
    ApprovedPathSpec,
    PathReadResult,
    PathSecurityError,
    validate_approved_path_spec,
)

__all__ = [
    "ALLOWED_COMMANDS",
    "APPROVED_HARDWARE_PATHS",
    "ApprovedPathReader",
    "ApprovedPathSpec",
    "CommandExecutionError",
    "CommandOutputLimitError",
    "CommandRunner",
    "CommandSecurityError",
    "CommandSpec",
    "CommandTimeoutError",
    "CommandUnavailableError",
    "EXPLICITLY_APPROVED_EXECUTABLES",
    "OPTIONAL_COMMANDS",
    "PathReadResult",
    "PathSecurityError",
    "validate_approved_path_spec",
    "validate_command_spec",
]
