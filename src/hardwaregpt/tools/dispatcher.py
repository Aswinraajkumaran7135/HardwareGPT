"""Deterministic, policy-enforcing tool dispatcher for untrusted requests.

Security guarantees:
1. Treats all incoming tool requests (including future LLM-generated payloads) as untrusted.
2. Uses an immutable mapping (``MappingProxyType``) from ``tool_id`` to static Python
   handlers — never uses ``eval``, ``exec``, ``importlib``, ``getattr``, or ``shell=True``.
3. Enforces request byte-size bounds, JSON nesting bounds, strict Pydantic validation
   (``extra="forbid"``, ``strict=True``), and least-privilege checks.
4. Logs only sanitized audit metadata via ``SecurityAuditLogger``.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hardwaregpt.inspectors.bios import inspect_bios
from hardwaregpt.inspectors.cpu import inspect_cpu
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.gpu import inspect_gpu
from hardwaregpt.inspectors.memory import inspect_memory
from hardwaregpt.inspectors.memory_advanced import inspect_advanced_memory
from hardwaregpt.inspectors.motherboard import inspect_motherboard
from hardwaregpt.inspectors.storage import inspect_storage
from hardwaregpt.inspectors.system import collect_hardware_snapshot
from hardwaregpt.models import DispatchStatus, ToolErrorDetail
from hardwaregpt.security.audit_log import SecurityAuditLogger, sanitize_audit_tool_id
from hardwaregpt.security.command_runner import (
    CommandConcurrencyError,
    CommandExecutionError,
    CommandOutputLimitError,
    CommandRunner,
    CommandSecurityError,
    CommandTimeoutError,
    CommandUnavailableError,
)
from hardwaregpt.security.path_reader import ApprovedPathReader, PathSecurityError
from hardwaregpt.security.privilege import (
    PermissionCategory,
    PrivilegePolicy,
    PrivilegeViolationError,
)
from hardwaregpt.tools.registry import TOOL_REGISTRY, HardwareSnapshotToolInput

MAX_DISPATCH_PAYLOAD_BYTES: int = 4096
MAX_JSON_DEPTH: int = 4
DEFAULT_MAX_CONCURRENT_DISPATCHES: int = 4
DEFAULT_DISPATCH_CONCURRENCY_WAIT_SECONDS: float = 5.0
_GLOBAL_DISPATCH_SEMAPHORE = threading.BoundedSemaphore(DEFAULT_MAX_CONCURRENT_DISPATCHES)
_POLICY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "sudo",
        "elevate",
        "root",
        "shell",
        "command",
        "cmd",
        "executable",
        "exe",
        "path",
        "filepath",
        "timeout",
        "timeout_seconds",
        "allowlist",
        "args",
        "argv",
        "persist_path",
        "log_path",
        "log_file",
        "audit_log",
        "max_output_bytes",
        "max_concurrent",
        "verify_executables",
        "reject_root_process",
    }
)

class ToolDispatchEnvelope(BaseModel):
    """Strict request envelope for untrusted tool calls."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    tool_id: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolDispatchResponse(BaseModel):
    """Structured outcome returned by ToolDispatcher."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    tool_id: str
    status: DispatchStatus
    permission_tier: PermissionCategory | None = None
    duration_ms: float
    data: dict[str, Any] | None = None
    error: ToolErrorDetail | None = None


ToolHandler = Callable[
    [BaseModel, CommandRunner, ApprovedPathReader],
    BaseModel,
]


def _handle_get_environment_info(
    _args: BaseModel,
    runner: CommandRunner,
    _reader: ApprovedPathReader,
) -> BaseModel:
    return inspect_environment(runner)


def _handle_get_cpu_info(
    _args: BaseModel,
    runner: CommandRunner,
    _reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_cpu(runner, environment=env)


def _handle_get_memory_info(
    _args: BaseModel,
    runner: CommandRunner,
    _reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_memory(runner, environment=env)


def _handle_get_memory_hardware_info(
    _args: BaseModel,
    runner: CommandRunner,
    _reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_advanced_memory(runner, environment=env)


def _handle_get_storage_info(
    _args: BaseModel,
    runner: CommandRunner,
    _reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_storage(runner, environment=env)


def _handle_get_gpu_info(
    _args: BaseModel,
    runner: CommandRunner,
    reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_gpu(runner, environment=env, path_reader=reader)


def _handle_get_motherboard_info(
    _args: BaseModel,
    runner: CommandRunner,
    reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_motherboard(runner, environment=env, path_reader=reader)


def _handle_get_bios_info(
    _args: BaseModel,
    runner: CommandRunner,
    reader: ApprovedPathReader,
) -> BaseModel:
    env = inspect_environment(runner)
    return inspect_bios(runner, environment=env, path_reader=reader)


def _handle_get_hardware_snapshot(
    args: BaseModel,
    runner: CommandRunner,
    reader: ApprovedPathReader,
) -> BaseModel:
    snapshot = collect_hardware_snapshot(runner, path_reader=reader)
    if isinstance(args, HardwareSnapshotToolInput) and not args.include_limitations:
        return snapshot.model_copy(update={"limitations": []})
    return snapshot


_STATIC_HANDLERS: MappingProxyType[str, ToolHandler] = MappingProxyType(
    {
        "get_environment_info": _handle_get_environment_info,
        "get_cpu_info": _handle_get_cpu_info,
        "get_memory_info": _handle_get_memory_info,
        "get_memory_hardware_info": _handle_get_memory_hardware_info,
        "get_storage_info": _handle_get_storage_info,
        "get_gpu_info": _handle_get_gpu_info,
        "get_motherboard_info": _handle_get_motherboard_info,
        "get_bios_info": _handle_get_bios_info,
        "get_hardware_snapshot": _handle_get_hardware_snapshot,
    }
)


def _check_depth_and_size(obj: Any, *, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise ValueError(f"Request exceeds maximum nesting depth ({MAX_JSON_DEPTH}).")
    if isinstance(obj, Mapping):
        if len(obj) > 32:
            raise ValueError("Request mapping contains too many keys.")
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > 128:
                raise ValueError("Request contains invalid or oversized key.")
            _check_depth_and_size(v, depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 32:
            raise ValueError("Request sequence contains too many items.")
        for item in obj:
            _check_depth_and_size(item, depth=depth + 1)
    elif isinstance(obj, str) and len(obj) > 1024:
        raise ValueError("Request contains oversized string value.")


def _contains_policy_override_attempt(raw_args: Mapping[str, Any]) -> str | None:
    for key in raw_args:
        if isinstance(key, str) and key.lower() in _POLICY_OVERRIDE_KEYS:
            return key
    return None


class _DeadlineRunner:
    """Enforces a shared tool-level timeout budget across all subprocess calls in a dispatch."""

    def __init__(self, inner: CommandRunner, *, deadline_monotonic: float, tool_timeout: float) -> None:
        self._inner = inner
        self._deadline = deadline_monotonic
        self._tool_timeout = tool_timeout

    def is_available(self, command_id: str) -> bool:
        return self._inner.is_available(command_id)

    def run(
        self,
        command_id: str,
        *,
        timeout_seconds: float | None = None,
        max_output_bytes: int | None = None,
    ) -> Any:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise CommandTimeoutError(
                f"Tool execution exceeded {self._tool_timeout:.2f}s timeout budget."
            )

        effective_timeout = remaining if timeout_seconds is None else min(timeout_seconds, remaining)
        if effective_timeout <= 0:
            raise CommandTimeoutError(
                f"Tool execution exceeded {self._tool_timeout:.2f}s timeout budget."
            )

        kwargs: dict[str, Any] = {"timeout_seconds": effective_timeout}
        if max_output_bytes is not None:
            kwargs["max_output_bytes"] = max_output_bytes
        return self._inner.run(command_id, **kwargs)


class ToolDispatcher:
    """Deterministic, policy-enforcing dispatcher for approved hardware tools."""

    def __init__(
        self,
        *,
        runner: CommandRunner | None = None,
        path_reader: ApprovedPathReader | None = None,
        privilege_policy: PrivilegePolicy | None = None,
        audit_logger: SecurityAuditLogger | None = None,
        concurrency_semaphore: threading.BoundedSemaphore | None = None,
        concurrency_wait_seconds: float = DEFAULT_DISPATCH_CONCURRENCY_WAIT_SECONDS,
    ) -> None:
        self._runner = runner or CommandRunner()
        self._path_reader = path_reader or ApprovedPathReader()
        self._policy = privilege_policy or PrivilegePolicy()
        self._audit = audit_logger or SecurityAuditLogger(
            approved_tool_ids=frozenset(TOOL_REGISTRY.keys()),
        )
        self._concurrency_semaphore = concurrency_semaphore or _GLOBAL_DISPATCH_SEMAPHORE
        self._concurrency_wait_seconds = concurrency_wait_seconds
        self._handlers = _STATIC_HANDLERS

    @property
    def audit_logger(self) -> SecurityAuditLogger:
        """Return the attached SecurityAuditLogger."""
        return self._audit

    def _reject(
        self,
        *,
        raw_tool_id: object,
        code: str,
        message: str,
        started: float,
        status: DispatchStatus = "rejected",
        permission_tier: PermissionCategory | None = None,
    ) -> ToolDispatchResponse:
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        safe_id = sanitize_audit_tool_id(
            raw_tool_id,
            approved_ids=frozenset(TOOL_REGISTRY.keys()),
        )
        audit_status = "permission_denied" if status == "permission_denied" else "rejected"
        self._audit.record(
            tool_id=raw_tool_id,
            status=audit_status,
            duration_ms=duration_ms,
            error_category=code,
            rejection_reason=message,
        )
        return ToolDispatchResponse(
            ok=False,
            tool_id=safe_id,
            status=status,
            permission_tier=permission_tier,
            duration_ms=duration_ms,
            data=None,
            error=ToolErrorDetail(code=code, message=message),
        )

    def dispatch_json(self, raw_payload: str | bytes) -> ToolDispatchResponse:
        """Validate and dispatch a raw JSON tool request string or bytes."""
        started = time.perf_counter()
        if isinstance(raw_payload, bytes):
            if len(raw_payload) > MAX_DISPATCH_PAYLOAD_BYTES:
                return self._reject(
                    raw_tool_id=None,
                    code="PayloadTooLarge",
                    message=f"Request payload exceeded {MAX_DISPATCH_PAYLOAD_BYTES} bytes.",
                    started=started,
                )
            try:
                raw_text = raw_payload.decode("utf-8")
            except UnicodeDecodeError:
                return self._reject(
                    raw_tool_id=None,
                    code="MalformedRequest",
                    message="Request payload is not valid UTF-8.",
                    started=started,
                )
        elif isinstance(raw_payload, str):
            if len(raw_payload.encode("utf-8", errors="replace")) > MAX_DISPATCH_PAYLOAD_BYTES:
                return self._reject(
                    raw_tool_id=None,
                    code="PayloadTooLarge",
                    message=f"Request payload exceeded {MAX_DISPATCH_PAYLOAD_BYTES} bytes.",
                    started=started,
                )
            raw_text = raw_payload
        else:
            return self._reject(
                raw_tool_id=None,
                code="InvalidRequestType",
                message="Request payload must be JSON text or UTF-8 bytes.",
                started=started,
            )

        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError:
            return self._reject(
                raw_tool_id=None,
                code="MalformedJSON",
                message="Request payload is not valid JSON.",
                started=started,
            )

        if not isinstance(decoded, dict):
            return self._reject(
                raw_tool_id=None,
                code="InvalidRequestType",
                message="Request JSON root must be an object.",
                started=started,
            )

        try:
            _check_depth_and_size(decoded)
            envelope = ToolDispatchEnvelope.model_validate(decoded)
        except (ValueError, ValidationError):
            return self._reject(
                raw_tool_id=decoded.get("tool_id"),
                code="InvalidRequestSchema",
                message="Tool request failed strict schema validation.",
                started=started,
            )

        return self.dispatch(envelope.tool_id, envelope.arguments)

    def dispatch(
        self,
        tool_id: object,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout_budget_seconds: float | None = None,
    ) -> ToolDispatchResponse:
        """Validate tool_id, arguments, and policy, then execute via immutable mapping."""
        started = time.perf_counter()

        if not isinstance(tool_id, str) or tool_id not in TOOL_REGISTRY or tool_id not in self._handlers:
            return self._reject(
                raw_tool_id=tool_id,
                code="UnknownTool",
                message="Requested tool identifier is not registered in TOOL_REGISTRY.",
                started=started,
            )

        tool_def = TOOL_REGISTRY[tool_id]

        raw_args: dict[str, Any]
        if arguments is None:
            raw_args = {}
        elif isinstance(arguments, Mapping):
            raw_args = dict(arguments)
        else:
            return self._reject(
                raw_tool_id=tool_id,
                code="InvalidArgumentsType",
                message="Tool arguments must be a key-value mapping.",
                started=started,
                permission_tier=tool_def.required_permission,
            )

        try:
            serialized_size = len(json.dumps(raw_args, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError):
            return self._reject(
                raw_tool_id=tool_id,
                code="InvalidArgumentsType",
                message="Tool arguments must be JSON-serializable primitives.",
                started=started,
                permission_tier=tool_def.required_permission,
            )

        if serialized_size > MAX_DISPATCH_PAYLOAD_BYTES:
            return self._reject(
                raw_tool_id=tool_id,
                code="PayloadTooLarge",
                message=f"Tool arguments exceeded {MAX_DISPATCH_PAYLOAD_BYTES} bytes.",
                started=started,
                permission_tier=tool_def.required_permission,
            )

        try:
            _check_depth_and_size(raw_args)
        except ValueError as exc:
            return self._reject(
                raw_tool_id=tool_id,
                code="PayloadTooLarge",
                message=str(exc),
                started=started,
                permission_tier=tool_def.required_permission,
            )

        override_key = _contains_policy_override_attempt(raw_args)
        if override_key is not None:
            return self._reject(
                raw_tool_id=tool_id,
                code="SecurityPolicyViolation",
                message="Requests cannot specify command, path, privilege, or policy overrides.",
                started=started,
                permission_tier=tool_def.required_permission,
            )

        try:
            validated_args = tool_def.input_model.model_validate(raw_args)
        except ValidationError:
            return self._reject(
                raw_tool_id=tool_id,
                code="ValidationError",
                message="Tool arguments failed strict input schema validation.",
                started=started,
                permission_tier=tool_def.required_permission,
            )

        try:
            decision = self._policy.authorize(
                tool_def.required_permission,
                elevation_requested=False,
            )
        except PrivilegeViolationError as exc:
            return self._reject(
                raw_tool_id=tool_id,
                code="PrivilegeViolation",
                message=str(exc),
                started=started,
                status="permission_denied",
                permission_tier=tool_def.required_permission,
            )

        if not decision.allowed:
            return self._reject(
                raw_tool_id=tool_id,
                code="PrivilegeViolation",
                message=decision.reason,
                started=started,
                status="permission_denied",
                permission_tier=tool_def.required_permission,
            )

        handler = self._handlers[tool_id]
        effective_timeout = tool_def.timeout_seconds
        sem_wait = self._concurrency_wait_seconds
        if timeout_budget_seconds is not None:
            if timeout_budget_seconds <= 0:
                return self._reject(
                    raw_tool_id=tool_id,
                    code="CommandTimeoutError",
                    message="Overall request deadline expired before tool execution.",
                    started=started,
                    status="error",
                    permission_tier=tool_def.required_permission,
                )
            effective_timeout = min(tool_def.timeout_seconds, float(timeout_budget_seconds))
            sem_wait = min(self._concurrency_wait_seconds, effective_timeout)

        acquired = self._concurrency_semaphore.acquire(timeout=sem_wait)
        if not acquired:
            return self._reject(
                raw_tool_id=tool_id,
                code="DispatchConcurrencyLimit",
                message="Concurrent tool dispatch limit reached; retry later.",
                started=started,
                status="error",
                permission_tier=tool_def.required_permission,
            )

        deadline = time.monotonic() + effective_timeout
        scoped_runner = _DeadlineRunner(
            self._runner,
            deadline_monotonic=deadline,
            tool_timeout=effective_timeout,
        )
        try:
            result_model = handler(validated_args, scoped_runner, self._path_reader)  # type: ignore[arg-type]
            if time.monotonic() > deadline:
                raise CommandTimeoutError(
                    f"Tool execution exceeded {effective_timeout:.2f}s timeout budget."
                )
            validated_output = tool_def.output_model.model_validate(result_model)
            data = validated_output.model_dump(mode="json")
        except (CommandSecurityError, PathSecurityError) as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._audit.record(
                tool_id=tool_id,
                status="rejected",
                duration_ms=duration_ms,
                error_category=exc.__class__.__name__,
                rejection_reason="Security boundary check failed during execution.",
            )
            return ToolDispatchResponse(
                ok=False,
                tool_id=tool_id,
                status="rejected",
                permission_tier=tool_def.required_permission,
                duration_ms=duration_ms,
                error=ToolErrorDetail(
                    code="SecurityBoundaryError",
                    message="Operation blocked by security boundary.",
                ),
            )
        except PrivilegeViolationError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._audit.record(
                tool_id=tool_id,
                status="permission_denied",
                duration_ms=duration_ms,
                error_category="PrivilegeViolationError",
                rejection_reason=str(exc),
            )
            return ToolDispatchResponse(
                ok=False,
                tool_id=tool_id,
                status="permission_denied",
                permission_tier=tool_def.required_permission,
                duration_ms=duration_ms,
                error=ToolErrorDetail(
                    code="PermissionDenied",
                    message="Insufficient privileges for requested hardware operation.",
                ),
            )
        except CommandUnavailableError:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._audit.record(
                tool_id=tool_id,
                status="unavailable",
                duration_ms=duration_ms,
                error_category="CommandUnavailableError",
            )
            return ToolDispatchResponse(
                ok=False,
                tool_id=tool_id,
                status="unavailable",
                permission_tier=tool_def.required_permission,
                duration_ms=duration_ms,
                error=ToolErrorDetail(
                    code="ToolUnavailable",
                    message="Required system utility is unavailable on this host.",
                ),
            )
        except (
            CommandTimeoutError,
            CommandOutputLimitError,
            CommandConcurrencyError,
            CommandExecutionError,
            ValueError,
        ) as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._audit.record(
                tool_id=tool_id,
                status="failed",
                duration_ms=duration_ms,
                error_category=exc.__class__.__name__,
            )
            return ToolDispatchResponse(
                ok=False,
                tool_id=tool_id,
                status="error",
                permission_tier=tool_def.required_permission,
                duration_ms=duration_ms,
                error=ToolErrorDetail(
                    code=exc.__class__.__name__,
                    message="Hardware inspection failed safely without exposing raw output.",
                ),
            )
        finally:
            self._concurrency_semaphore.release()

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        model_status = data.get("status") if isinstance(data, dict) else None
        audit_status = "unavailable" if model_status == "unavailable" else "succeeded"
        self._audit.record(
            tool_id=tool_id,
            status=audit_status,
            duration_ms=duration_ms,
        )
        return ToolDispatchResponse(
            ok=True,
            tool_id=tool_id,
            status="success",
            permission_tier=tool_def.required_permission,
            duration_ms=duration_ms,
            data=data,
        )

    def _wrap_normalized_response(
        self,
        resp: ToolDispatchResponse,
        *,
        max_response_bytes: int = 65_536,
    ) -> Any:
        """Normalize a validated ToolDispatchResponse into AIReadyResponseEnvelope."""
        from datetime import datetime, timezone

        from hardwaregpt.models import (
            CpuInfo,
            EnvironmentInfo,
            HardwareSnapshot,
            MemoryInfo,
            StorageInfo,
        )
        from hardwaregpt.normalization.capabilities import assess_capabilities
        from hardwaregpt.normalization.envelope import build_ai_ready_envelope
        from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot

        now_utc = datetime.now(timezone.utc)
        if not resp.ok or resp.data is None:
            return build_ai_ready_envelope(
                tool_id=resp.tool_id,
                execution_status=resp.status,
                observation_timestamp=now_utc,
                generated_at_utc=now_utc,
                sanitized_error=resp.error,
                max_response_bytes=max_response_bytes,
            )

        tool_to_component = {
            "get_environment_info": "environment",
            "get_cpu_info": "cpu",
            "get_memory_info": "memory",
            "get_memory_hardware_info": "memory_hardware",
            "get_storage_info": "storage",
            "get_gpu_info": "gpu",
            "get_motherboard_info": "motherboard",
            "get_bios_info": "bios",
        }

        if resp.tool_id == "get_hardware_snapshot":
            snapshot = HardwareSnapshot.model_validate(resp.data)
            inspected = None
        else:
            component_name = tool_to_component[resp.tool_id]
            placeholder_env = EnvironmentInfo(
                hostname="unknown",
                kernel_release="unknown",
                kernel_version="unknown",
                architecture="unknown",
                is_wsl=False,
                scope="unknown",
                scope_note="Not inspected in this selective request.",
            )
            placeholder_cpu = CpuInfo(
                architecture="unknown",
                model_name="unknown",
                logical_cpus=0,
                scope="unknown",
            )
            placeholder_mem = MemoryInfo(
                total_bytes=0,
                used_bytes=0,
                free_bytes=0,
                shared_bytes=0,
                buffers_cached_bytes=0,
                available_bytes=0,
                swap_total_bytes=0,
                swap_used_bytes=0,
                swap_free_bytes=0,
                scope="unknown",
            )
            placeholder_storage = StorageInfo(scope="unknown")

            kwargs: dict[str, Any] = {
                "collected_at_utc": now_utc,
                "environment": placeholder_env,
                "cpu": placeholder_cpu,
                "memory": placeholder_mem,
                "storage": placeholder_storage,
            }
            if component_name == "memory_hardware":
                from hardwaregpt.models import AdvancedMemoryInfo

                kwargs["memory_hardware"] = AdvancedMemoryInfo.model_validate(resp.data)
            elif component_name in ("environment", "cpu", "memory", "storage", "gpu", "motherboard", "bios"):
                model_cls = TOOL_REGISTRY[resp.tool_id].output_model
                kwargs[component_name] = model_cls.model_validate(resp.data)

            snapshot = HardwareSnapshot(**kwargs)
            inspected = (component_name,)

        report, evidence = normalize_hardware_snapshot(
            snapshot,
            inspected_components=inspected,
        )
        capabilities = assess_capabilities(report, evidence)
        return build_ai_ready_envelope(
            tool_id=resp.tool_id,
            execution_status=resp.status,
            observation_timestamp=report.observation_timestamp,
            generated_at_utc=datetime.now(timezone.utc),
            report=report,
            evidence=evidence,
            capabilities=capabilities,
            max_response_bytes=max_response_bytes,
        )

    def dispatch_normalized(
        self,
        tool_id: object,
        arguments: Mapping[str, Any] | None = None,
        *,
        max_response_bytes: int = 65_536,
    ) -> Any:
        """Dispatch through the Phase 3 security boundary and return AIReadyResponseEnvelope."""
        resp = self.dispatch(tool_id, arguments)
        return self._wrap_normalized_response(resp, max_response_bytes=max_response_bytes)

    def dispatch_normalized_json(
        self,
        raw_payload: str | bytes,
        *,
        max_response_bytes: int = 65_536,
    ) -> Any:
        """Validate raw JSON via dispatch_json and return AIReadyResponseEnvelope."""
        resp = self.dispatch_json(raw_payload)
        return self._wrap_normalized_response(resp, max_response_bytes=max_response_bytes)
