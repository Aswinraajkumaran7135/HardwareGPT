"""Typed presentation adapter connecting Streamlit UI cleanly to Phase 1–7 backend."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.grounding import filter_llm_context_facts
from hardwaregpt.ai.models import VerifiedFactCitation
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.conversation.models import ChatTurnResponse
from hardwaregpt.llm.client import OllamaClient
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.models import (
    AdvancedMemoryInfo,
    BiosInfo,
    CpuInfo,
    EnvironmentInfo,
    GpuInfo,
    HardwareSnapshot,
    MemoryInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import CapabilitySummary, assess_capabilities
from hardwaregpt.normalization.evidence import EvidenceFact
from hardwaregpt.normalization.normalizer import (
    NormalizedHardwareReport,
    NormalizedStorage,
    normalize_hardware_snapshot,
)
from hardwaregpt.security.privilege import PrivilegePolicy
from hardwaregpt.tools.dispatcher import ToolDispatcher
from hardwaregpt.tools.registry import TOOL_REGISTRY, ToolAvailabilityInfo, get_tool_catalog
from hardwaregpt.ui.config import UIConfig
from hardwaregpt.ui.theme import sanitize_ui_text

_ALL_COMPONENTS = (
    "environment",
    "cpu",
    "memory",
    "memory_hardware",
    "storage",
    "gpu",
    "motherboard",
    "bios",
)

SECTION_TO_TOOL: dict[str, tuple[str, ...]] = {
    "overview": ("get_hardware_snapshot",),
    "cpu": ("get_cpu_info",),
    "memory": ("get_memory_info", "get_memory_hardware_info"),
    "storage": ("get_storage_info",),
    "gpu": ("get_gpu_info",),
    "motherboard": ("get_motherboard_info",),
    "bios": ("get_bios_info",),
}


class OllamaHealthSnapshot(BaseModel):
    """Timestamped Ollama connection status so UI never implies stale ONLINE state is live."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    healthy: bool
    endpoint: str
    model: str
    version: str | None = None
    error: str | None = None
    checked_at_utc: datetime
    checked_mono: float
    verified: bool = True
    model_available: bool | None = None


class DashboardObservationBundle(BaseModel):
    """Privacy-filtered, normalized UI dashboard observation bundle with valid evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    section: str
    report: NormalizedHardwareReport
    evidence: tuple[EvidenceFact, ...]
    capabilities: CapabilitySummary
    observed_at_utc: datetime
    observed_mono: float
    refresh_error: str | None = None
    is_stale_retained: bool = False


def _prune_ui_evidence_lineage(evidence: tuple[EvidenceFact, ...]) -> tuple[EvidenceFact, ...]:
    """Filter PII (hostnames/Windows mount paths) and prune any orphaned derived facts."""
    safe_facts = filter_llm_context_facts(evidence)
    kept = list(safe_facts)
    changed = True
    while changed:
        changed = False
        kept_ids = {f.fact_id for f in kept}
        next_kept: list[EvidenceFact] = []
        for fact in kept:
            if fact.derived_from and any(dep not in kept_ids for dep in fact.derived_from):
                changed = True
                continue
            next_kept.append(fact)
        kept = next_kept
    return tuple(kept)


def _redact_report_for_ui(report: NormalizedHardwareReport) -> NormalizedHardwareReport:
    """Remove private hostname and mask Windows host mount targets before caching in UI state."""
    safe_env = report.environment.model_copy(
        update={
            "hostname": None,
            "scope_note": sanitize_ui_text(report.environment.scope_note, max_len=256),
        }
    )
    safe_fs = tuple(
        fs.model_copy(
            update={
                "target": "[windows_host_drive]" if fs.classification == "windows_host_drive" else fs.target,
                "source": "[windows_host_source]" if fs.classification == "windows_host_drive" else fs.source,
            }
        )
        for fs in report.storage.filesystems
    )
    safe_storage: NormalizedStorage = report.storage.model_copy(update={"filesystems": safe_fs})
    return report.model_copy(update={"environment": safe_env, "storage": safe_storage})


@dataclass
class _SessionRequestGuard:
    lock: threading.Lock = field(default_factory=threading.Lock)
    in_flight: bool = False
    active_request_id: str | None = None
    seen_submission_tokens: list[str] = field(default_factory=list)


class HardwareGPTService:
    """Shared thread-safe backend adapter for the Streamlit UI layer."""

    def __init__(
        self,
        *,
        ui_config: UIConfig | None = None,
        llm_config: LLMConfig | None = None,
        orch_config: OrchestrationConfig | None = None,
        conv_config: ConversationConfig | None = None,
        dispatcher: ToolDispatcher | None = None,
        client: OllamaClient | None = None,
        orchestrator: HardwareAssistantOrchestrator | None = None,
        conversation_manager: ConversationManager | None = None,
    ) -> None:
        self._ui_cfg = ui_config or UIConfig()
        self._llm_cfg = llm_config or LLMConfig()
        self._orch_cfg = orch_config or OrchestrationConfig(
            enable_hybrid_routing=True,
            enable_structured_presentation=True,
        )
        self._conv_cfg = conv_config or ConversationConfig()
        self._policy = PrivilegePolicy()
        self._dispatcher = dispatcher or ToolDispatcher(privilege_policy=self._policy)
        self._client = client or OllamaClient(config=self._llm_cfg)
        self._orchestrator = orchestrator or HardwareAssistantOrchestrator(
            client=self._client,
            dispatcher=self._dispatcher,
            config=self._orch_cfg,
        )
        self._conv_mgr = conversation_manager or ConversationManager(
            orchestrator=self._orchestrator,
            config=self._conv_cfg,
            orchestration_config=self._orch_cfg,
        )
        self._health_lock = threading.Lock()
        self._cached_health: OllamaHealthSnapshot | None = None
        self._guards_lock = threading.Lock()
        self._guards: dict[str, _SessionRequestGuard] = {}

    @property
    def ui_config(self) -> UIConfig:
        return self._ui_cfg

    @property
    def llm_config(self) -> LLMConfig:
        return self._llm_cfg

    @property
    def orchestration_config(self) -> OrchestrationConfig:
        return self._orch_cfg

    @property
    def conversation_config(self) -> ConversationConfig:
        return self._conv_cfg

    @property
    def conversation_manager(self) -> ConversationManager:
        return self._conv_mgr

    def ensure_unprivileged(self) -> None:
        self._policy.ensure_unprivileged_process()

    def peek_ollama_status(self) -> OllamaHealthSnapshot:
        """Return latest cached Ollama health snapshot or explicit UNVERIFIED without network call."""
        with self._health_lock:
            if self._cached_health is not None:
                return self._cached_health
        return OllamaHealthSnapshot(
            healthy=False,
            endpoint=self._llm_cfg.endpoint,
            model=self._llm_cfg.model,
            verified=False,
            model_available=None,
            checked_at_utc=datetime.now(timezone.utc),
            checked_mono=time.monotonic(),
        )

    def get_ollama_status(self, *, force: bool = False) -> OllamaHealthSnapshot:
        now_mono = time.monotonic()
        with self._health_lock:
            if (
                not force
                and self._cached_health is not None
                and (now_mono - self._cached_health.checked_mono) < self._ui_cfg.ollama_status_cache_seconds
            ):
                return self._cached_health

        try:
            healthy, version, err = self._client.check_health()
        except Exception as exc:
            healthy, version, err = False, None, str(exc) or "Ollama health check failed."

        model_available: bool | None = None
        if healthy:
            try:
                models = self._client.list_models()
                target_tag = self._llm_cfg.model.lower()
                model_available = any(
                    m.name.lower() == target_tag or m.name.lower().startswith(f"{target_tag}:")
                    for m in models
                )
                if not model_available and err is None:
                    err = f"Configured model '{self._llm_cfg.model}' is not installed in Ollama."
            except Exception:
                model_available = None

        snap = OllamaHealthSnapshot(
            healthy=healthy,
            endpoint=self._llm_cfg.endpoint,
            model=self._llm_cfg.model,
            version=sanitize_ui_text(version, max_len=64) if version else None,
            error=sanitize_ui_text(err, max_len=200) if err else None,
            checked_at_utc=datetime.now(timezone.utc),
            checked_mono=time.monotonic(),
            verified=True,
            model_available=model_available,
        )
        with self._health_lock:
            self._cached_health = snap
        return snap

    def get_approved_tool_catalog(self) -> tuple[ToolAvailabilityInfo, ...]:
        return tuple(get_tool_catalog(path_reader=self._dispatcher._path_reader))  # noqa: SLF001

    def inspect_dashboard_section(self, section: str) -> DashboardObservationBundle:
        """Inspect approved component(s) via ToolDispatcher and return privacy-filtered evidence."""
        self.ensure_unprivileged()
        now_utc = datetime.now(timezone.utc)
        now_mono = time.monotonic()

        if section == "overview":
            resp = self._dispatcher.dispatch("get_hardware_snapshot", {"include_limitations": True})
            if not resp.ok or resp.data is None:
                raise RuntimeError(sanitize_ui_text(resp.error.message if resp.error else "Hardware inspection failed."))
            snapshot = HardwareSnapshot.model_validate(resp.data)
            inspected: tuple[str, ...] | None = _ALL_COMPONENTS
        else:
            tools = SECTION_TO_TOOL.get(section)
            if not tools:
                raise ValueError(f"Unsupported dashboard section: {section!r}")
            snapshot, inspected = self._collect_selective_snapshot(tools)

        raw_report, raw_evidence = normalize_hardware_snapshot(
            snapshot,
            inspected_components=inspected,
        )
        safe_evidence = _prune_ui_evidence_lineage(raw_evidence)
        safe_report = _redact_report_for_ui(raw_report)
        capabilities = assess_capabilities(safe_report, safe_evidence)

        return DashboardObservationBundle(
            section=section,
            report=safe_report,
            evidence=safe_evidence,
            capabilities=capabilities,
            observed_at_utc=safe_report.observation_timestamp if safe_report.observation_timestamp else now_utc,
            observed_mono=now_mono,
        )

    def _collect_selective_snapshot(
        self,
        tool_ids: tuple[str, ...],
    ) -> tuple[HardwareSnapshot, tuple[str, ...]]:
        now_utc = datetime.now(timezone.utc)
        kwargs: dict[str, Any] = {
            "collected_at_utc": now_utc,
            "environment": EnvironmentInfo(
                hostname="unknown",
                kernel_release="unknown",
                kernel_version="unknown",
                architecture="unknown",
                is_wsl=False,
                scope="unknown",
                scope_note="Not inspected in this selective request.",
            ),
            "cpu": CpuInfo(architecture="unknown", model_name="unknown", logical_cpus=0, scope="unknown"),
            "memory": MemoryInfo(
                total_bytes=0, used_bytes=0, free_bytes=0, shared_bytes=0,
                buffers_cached_bytes=0, available_bytes=0,
                swap_total_bytes=0, swap_used_bytes=0, swap_free_bytes=0,
                scope="unknown",
            ),
            "storage": StorageInfo(scope="unknown"),
        }
        inspected: list[str] = []
        mapping = {
            "get_environment_info": ("environment", EnvironmentInfo),
            "get_cpu_info": ("cpu", CpuInfo),
            "get_memory_info": ("memory", MemoryInfo),
            "get_memory_hardware_info": ("memory_hardware", AdvancedMemoryInfo),
            "get_storage_info": ("storage", StorageInfo),
            "get_gpu_info": ("gpu", GpuInfo),
            "get_motherboard_info": ("motherboard", MotherboardInfo),
            "get_bios_info": ("bios", BiosInfo),
        }
        for tid in tool_ids:
            resp = self._dispatcher.dispatch(tid, {})
            if not resp.ok or resp.data is None:
                raise RuntimeError(sanitize_ui_text(resp.error.message if resp.error else f"Tool {tid} failed."))
            comp_key, model_cls = mapping[tid]
            kwargs[comp_key] = model_cls.model_validate(resp.data)
            inspected.append(comp_key)
        return HardwareSnapshot(**kwargs), tuple(inspected)

    def create_chat_session(self) -> str:
        sid = self._conv_mgr.start_session()
        with self._guards_lock:
            self._guards[sid] = _SessionRequestGuard()
        return sid

    def reset_chat_session(self, session_id: str) -> None:
        self._conv_mgr.reset_session(session_id)

    def close_chat_session(self, session_id: str) -> None:
        self._conv_mgr.end_session(session_id)
        with self._guards_lock:
            self._guards.pop(session_id, None)

    def get_session_epoch(self, session_id: str) -> int:
        sess = self._conv_mgr.store._get_live_session(session_id)  # noqa: SLF001
        return sess.state.session_epoch

    def get_session_context_view(self, session_id: str | None) -> Any:
        if not session_id:
            return None
        try:
            return self._conv_mgr.get_context_view(session_id)
        except Exception:
            return None

    def _get_guard(self, session_id: str) -> _SessionRequestGuard:
        with self._guards_lock:
            if session_id not in self._guards:
                self._guards[session_id] = _SessionRequestGuard()
            return self._guards[session_id]

    def submit_chat_turn(
        self,
        session_id: str,
        raw_question: str,
        *,
        submission_token: str | None = None,
    ) -> tuple[ChatTurnResponse | None, str | None, bool]:
        """Execute a chat turn with server-side duplicate/replay & epoch guards.

        Returns `(response, error_message, epoch_changed)`.
        """
        guard = self._get_guard(session_id)
        req_id = uuid.uuid4().hex
        token = submission_token or req_id

        with guard.lock:
            if guard.in_flight:
                return None, "Another AI request is already running in this browser session.", False
            if token in guard.seen_submission_tokens:
                return None, "Duplicate or replayed submission ignored.", False
            guard.in_flight = True
            guard.active_request_id = req_id
            guard.seen_submission_tokens.append(token)
            if len(guard.seen_submission_tokens) > 32:
                guard.seen_submission_tokens = guard.seen_submission_tokens[-32:]

        try:
            start_epoch = self.get_session_epoch(session_id)
        except Exception as exc:
            with guard.lock:
                guard.in_flight = False
                guard.active_request_id = None
            return None, sanitize_ui_text(str(exc), max_len=200), True

        try:
            resp = self._conv_mgr.handle_turn(session_id, raw_question)
            try:
                end_epoch = self.get_session_epoch(session_id)
                epoch_changed = end_epoch != start_epoch
            except Exception:
                epoch_changed = True
            return resp, None, epoch_changed
        finally:
            with guard.lock:
                if guard.active_request_id == req_id:
                    guard.in_flight = False
                    guard.active_request_id = None
