"""Security primitives for HardwareGPT."""

from hardwaregpt.security.audit_log import (
    AuditStatus,
    SecurityAuditEvent,
    SecurityAuditLogger,
    sanitize_audit_text,
    sanitize_audit_tool_id,
)
from hardwaregpt.security.command_runner import (
    ALLOWED_COMMANDS,
    EXPLICITLY_APPROVED_EXECUTABLES,
    OPTIONAL_COMMANDS,
    CommandConcurrencyError,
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
from hardwaregpt.security.privilege import (
    PermissionCategory,
    PrivilegeDecision,
    PrivilegePolicy,
    PrivilegeViolationError,
)

__all__ = [
    "ALLOWED_COMMANDS",
    "APPROVED_HARDWARE_PATHS",
    "ApprovedPathReader",
    "ApprovedPathSpec",
    "AuditStatus",
    "CommandConcurrencyError",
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
    "PermissionCategory",
    "PrivilegeDecision",
    "PrivilegePolicy",
    "PrivilegeViolationError",
    "SecurityAuditEvent",
    "SecurityAuditLogger",
    "sanitize_audit_text",
    "sanitize_audit_tool_id",
    "validate_approved_path_spec",
    "validate_command_spec",
]
