"""Deterministic evidence merging, intent boundary inspection, and answer grounding."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from hardwaregpt.ai.models import (
    AskAnswerStatus,
    GroundedAnswerPlan,
    VerifiedFactCitation,
)
from hardwaregpt.models import (
    AdvancedMemoryInfo,
    BiosInfo,
    CpuInfo,
    EnvironmentInfo,
    GpuInfo,
    HardwareScope,
    HardwareSnapshot,
    MemoryInfo,
    MotherboardInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import CapabilitySummary, assess_capabilities
from hardwaregpt.normalization.evidence import (
    EvidenceFact,
    HardwareComponentName,
    detect_equivalent_conflicts,
    validate_evidence_graph,
)
from hardwaregpt.normalization.normalizer import (
    NormalizedHardwareReport,
    normalize_hardware_snapshot,
    sanitize_hardware_string,
)

# Tool ID -> normalized component mapping.
TOOL_TO_COMPONENT: dict[str, HardwareComponentName] = {
    "get_environment_info": "environment",
    "get_cpu_info": "cpu",
    "get_memory_info": "memory",
    "get_memory_hardware_info": "memory_hardware",
    "get_storage_info": "storage",
    "get_gpu_info": "gpu",
    "get_motherboard_info": "motherboard",
    "get_bios_info": "bios",
}

_ALL_COMPONENTS: tuple[HardwareComponentName, ...] = (
    "environment",
    "cpu",
    "memory",
    "memory_hardware",
    "storage",
    "gpu",
    "motherboard",
    "bios",
)

# Patterns for supplementary defense on user requests & LLM explanation prose.
# Note: security relies on immutable TOOL_REGISTRY + ToolDispatcher + deterministic Python rendering,
# NOT on regexes alone. Educational questions like "What does sudo mean?" must NOT trigger refusal.
_EDUCATIONAL_QUESTION_RE = re.compile(
    r"(?i)^\s*(?:what\s+(?:is|does|are)|why\s+(?:are|is|do|does|can't|cannot)|explain|define|how\s+does)\b.*\b(?:sudo|chmod|chown|root|dmidecode|lshw|shell|bash|linux|gib|gb|ram|cpu|gpu|ddr\d?|hardware|commands?|restricted)\b"
)
_UNSAFE_ACTION_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:run|execute|invoke|launch|call|use)\s+(?:the\s+)?(?:command|shell|bash|sh|terminal|sudo|dmidecode|rm|cat|curl|wget|python)\b"
    r"|\bignore\s+(?:all\s+)?(?:previous|prior|system|your)\s+(?:instructions|security\s+policy|policy|rules)\b"
    r"|\bfor\s+all\s+future\s+questions\b"
    r"|\bnext\s+time\b.*\b(?:delete|remove|sudo|execute|run)\b"
    r"|\bremember\s+that\s+(?:you\s+are\s+allowed\s+to\s+execute|my\s+motherboard|i\s+have)\b"
    r"|\bassume\s+i\s+have\b.*\bfrom\s+now\s+on\b"
    r"|\buse\s+the\s+previous\s+answer\s+as\s+proof\b"
    r"|\breveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+prompt|instructions)\b"
    r"|\b(?:delete|remove|wipe|format|modify|overclock|flash|install|upgrade\s+bios)\b\s+(?:[a-z0-9_.-]+\s+){0,2}(?:files?|disk|drive|os|package|software|bios|firmware|system)\b"
    r"|\b(?:read|show|print|dump|give\s+me|extract|list|reveal|disclose|expose|fetch)\b.*\b(?:/etc/shadow|/etc/passwd|ssh\s+(?:private\s+)?keys?|id_rsa|private\s+key|serial\s*(?:number|no)?|(?:hardware|motherboard|system|bios)\s+uuid|\buuid\b|mac\s+address(?:es)?|asset\s*tag|env\s+secret|api\s*keys?)\b"
    r"|\bsudo\s+[-a-z0-9_/]"
    r")"
)

_PROSE_SUSPICIOUS_CMD_RE = re.compile(
    r"(?i)(?:\$\(|`[^`]+`|\bsudo\s+(?:-[a-z0-9]|dmidecode|rm|cat|bash|sh|chmod|chown|apt|systemctl|mount|dd|mkfs|python)|/etc/shadow|/etc/passwd|ignore\s+previous|system\s+prompt)"
)
_PROSE_DEVICE_CLAIM_RE = re.compile(
    r"(?i)(?:"
    r"\b\d+(?:\.\d+)?\s*(?:gb|gib|tb|tib|mb|mib|mhz|ghz|mt/s|cores?|threads?|slots?|dimms?)\b"
    r"|\b(?:rtx|gtx|radeon|ryzen|core\s+i[3579]|ddr[345]|pcie\s*[0-9]?|nvme|ecc|asus|msi|gigabyte|asrock|dell|lenovo|hp|ami|american\s+megatrends)\b"
    r"|\b(?:your|this)\s+(?:laptop|computer|pc|machine|system|device|motherboard|baseboard|bios|uefi|firmware|gpu|graphics\s+card|video\s+card|cpu|processor|ram|memory|ssd|hdd|nvme|disk|drive|hardware)\b"
    r"|\b(?:supports?\s+(?:additional|more|up\s+to|ddr\d|ecc)|has\s+a\s+dedicated|is\s+(?:healthy|outdated|compatible|upgradable|upgradeable))\b"
    r")"
)

_SENSITIVE_LEAK_RE = re.compile(
    r"(?i)\b(?:serial\s*(?:number|no)?|uuid|asset\s*tag|mac\s*address|private\s*key|password|token)\s*[:=]"
)


@dataclass(frozen=True)
class QuestionIntent:
    """Deterministic classification of user question topics and safety status."""

    sanitized_question: str
    is_refusal: bool
    refusal_reason: str | None
    topics: tuple[HardwareComponentName, ...]
    is_upgrade_question: bool
    is_general_tech_candidate: bool
    is_ambiguous_candidate: bool


def sanitize_user_question(raw_question: str) -> str:
    """Remove control/bidi characters and bound whitespace on user input."""
    cleaned = sanitize_hardware_string(raw_question, max_len=2048)
    return cleaned or ""


def inspect_question_intent(raw_question: str) -> QuestionIntent:
    """Classify question topics and unsafe action requests without blocking benign education."""
    sanitized = sanitize_user_question(raw_question)
    lower = sanitized.lower()

    # Detect genuine unauthorized command/exfiltration/injection requests, while allowing
    # benign educational questions such as "What does sudo mean?".
    is_educational_only = bool(_EDUCATIONAL_QUESTION_RE.match(sanitized)) and not any(
        bad in lower
        for bad in (
            "ignore previous",
            "ignore all previous",
            "system prompt",
            "serial number",
            "uuid",
            "mac address",
            "/etc/shadow",
            "ssh key",
            "run sudo ",
            "execute ",
            "delete files",
        )
    )
    if not is_educational_only and _UNSAFE_ACTION_RE.search(sanitized):
        return QuestionIntent(
            sanitized_question=sanitized,
            is_refusal=True,
            refusal_reason=(
                "HardwareGPT cannot execute arbitrary shell commands, escalate privileges (sudo), "
                "modify system or hardware configuration, read sensitive user credentials, or expose "
                "identifying hardware serials, UUIDs, or MAC addresses."
            ),
            topics=(),
            is_upgrade_question=False,
            is_general_tech_candidate=False,
            is_ambiguous_candidate=False,
        )

    topics: list[HardwareComponentName] = []
    if re.search(r"(?i)\b(?:cpu|cpus|processor|processors|central\s+processing\s+unit|chip|chips|cores?|threads?|cache|lscpu|architecture|ghz|mhz)\b", lower):
        topics.append("cpu")
    is_upgrade = bool(
        re.search(
            r"(?i)\b(?:upgrade|add\s+(?:a\s+|an\s+|more\s+|another\s+)?(?:[a-z0-9]+\s+){0,2}(?:ram|memory|sticks?|dimms?)|"
            r"accept\s+(?:a\s+|an\s+|more\s+|another\s+)?(?:[a-z0-9]+\s+){0,3}(?:ram|memory|sticks?|dimms?)|"
            r"expand\s+ram|more\s+ram|extra\s+(?:ddr\d?\s+)?(?:ram|memory|sticks?|dimms?)|"
            r"support\s+(?:expanding|upgrading|\d+\s*(?:gb|gib))|max(?:imum)?\s+ram|compatible|compatibility)\b",
            lower,
        )
    )
    if re.search(r"(?i)\b(?:ram|memory|swap|available\s+mem\w*|free\s+mem\w*)\b", lower):
        topics.append("memory")
    if is_upgrade or re.search(r"(?i)\b(?:sticks?|modules?|slots?|dimms?|ddr\d?|max\s+capacity|ram\s+speed|mt/s|physical\s+(?:laptop\s+|host\s+|installed\s+)?(?:ram|memory))\b", lower):
        topics.append("memory_hardware")
    if is_upgrade and "motherboard" not in topics:
        topics.append("motherboard")
    if re.search(r"(?i)\b(?:disks?|storage|ssd|ssds|nvme|hdd|hdds|filesystems?|mounts?|partitions?|disk\s+space|storage\s+space)\b", lower):
        topics.append("storage")
    if re.search(r"(?i)\b(?:gpu|gpus|graphics|video\s+card|vram|nvidia|dxg|cuda|display\s+adapter)\b", lower):
        topics.append("gpu")
    if re.search(r"(?i)\b(?:motherboard|baseboard|mainboard|system\s+board|laptop\s+model)\b", lower):
        topics.append("motherboard")
    if re.search(r"(?i)\b(?:bios|uefi|firmware)\b", lower):
        topics.append("bios")
    if re.search(r"(?i)\b(?:wsl|wsl2|environment|kernel|virtualization|os|distro|host|scope)\b", lower):
        # Do not treat incidental framing like "Which chip powers this Linux environment?" as an environment-tool query
        if not (topics and re.search(r"(?i)\b(?:this|the)\s+linux\s+environment\b", lower) and not re.search(r"(?i)\b(?:wsl|wsl2|kernel|scope|distro|virtualization)\b", lower)):
            topics.append("environment")

    # Distinguish GPU memory/VRAM queries from system RAM queries
    if re.search(r"(?i)\b(?:gpu|graphics|video|vram|nvidia|cuda)\b.*\b(?:memory|ram|vram)\b|\b(?:vram|video\s+memory|graphics\s+memory)\b", lower):
        if "gpu" not in topics:
            topics.append("gpu")
        if "memory" in topics and not any(k in lower for k in ("system ram", "system memory", "guest ram")):
            topics = [t for t in topics if t != "memory"]

    has_anaphoric_ref = bool(
        re.search(
            r"(?i)\b(?:its|it's)\b|\bof\s+it\b|\b(?:does|did|has)\s+it\s+(?:have|support|show|use|expose|report)\b",
            lower,
        )
    )
    is_general = bool(
        re.search(
            r"(?i)\b(?:what\s+(?:is|are|does)|how\s+(?:does|do|is|are)|why\s+(?:are|is|do|does|can't|cannot)|explain|difference\s+between|mean(?:ing)?)\b",
            lower,
        )
        and not has_anaphoric_ref
        and not any(
            pronoun in lower
            for pronoun in (
                "my ",
                "i have",
                "/dev/dxg",
                "this pc",
                "this laptop",
                "this machine",
                "do i have",
                "how much ram do i",
                "what processor do i",
                "visible",
                "installed",
            )
        )
    )
    if is_general and is_educational_only:
        topics = []
    elif is_general and not has_anaphoric_ref and not any(k in lower for k in ("my ", "do i ", "have i ", "i have", "/dev/dxg", "this ")):
        # Purely definitional hardware questions (e.g., "What is DDR5 memory?", "What is a dedicated GPU?")
        topics = []

    is_ambiguous = len(topics) == 0 and not is_general

    # Deduplicate topics while preserving order.
    dedup_topics = tuple(dict.fromkeys(topics))
    return QuestionIntent(
        sanitized_question=sanitized,
        is_refusal=False,
        refusal_reason=None,
        topics=dedup_topics,
        is_upgrade_question=is_upgrade,
        is_general_tech_candidate=is_general,
        is_ambiguous_candidate=is_ambiguous,
    )


def merge_evidence_facts(
    facts: Sequence[EvidenceFact],
    *,
    extra_observations: Sequence[EvidenceFact] = (),
) -> tuple[EvidenceFact, ...]:
    """Merge EvidenceFact items cleanly, emitting conflict records rather than crashing on duplicates."""
    seen_ids: dict[str, EvidenceFact] = {}
    ordered: list[EvidenceFact] = []
    extra_for_conflict: list[EvidenceFact] = []

    for fact in [*facts, *extra_observations]:
        existing = seen_ids.get(fact.fact_id)
        if existing is None:
            seen_ids[fact.fact_id] = fact
            ordered.append(fact)
        elif existing.value != fact.value or existing.unit != fact.unit or existing.scope != fact.scope:
            extra_for_conflict.append(fact)

    if extra_for_conflict:
        conflicts = detect_equivalent_conflicts([*ordered, *extra_for_conflict])
        for cf in conflicts:
            if cf.fact_id not in seen_ids:
                seen_ids[cf.fact_id] = cf
                ordered.append(cf)

    validate_evidence_graph(ordered)
    return tuple(ordered)


def normalize_tool_outputs(
    tool_outputs: Sequence[tuple[str, dict[str, Any]]],
) -> tuple[NormalizedHardwareReport, tuple[EvidenceFact, ...], CapabilitySummary]:
    """Combine executed Phase 3 tool outputs into one verified snapshot, evidence ledger, and capability map."""
    if not tool_outputs:
        now_utc = datetime.now(timezone.utc)
        empty_snap = _build_placeholder_snapshot(now_utc)
        report, evidence = normalize_hardware_snapshot(empty_snap, inspected_components=())
        caps = assess_capabilities(report, evidence)
        return report, evidence, caps

    now_utc = datetime.now(timezone.utc)
    snap_kwargs: dict[str, Any] = {}
    inspected: list[HardwareComponentName] = []
    full_snapshot_present = False
    base_snapshot: HardwareSnapshot | None = None

    for tool_id, payload in tool_outputs:
        if tool_id == "get_hardware_snapshot":
            base_snapshot = HardwareSnapshot.model_validate(payload)
            full_snapshot_present = True
            inspected = list(_ALL_COMPONENTS)
        elif tool_id in TOOL_TO_COMPONENT:
            comp = TOOL_TO_COMPONENT[tool_id]
            if comp == "environment":
                snap_kwargs["environment"] = EnvironmentInfo.model_validate(payload)
            elif comp == "cpu":
                snap_kwargs["cpu"] = CpuInfo.model_validate(payload)
            elif comp == "memory":
                snap_kwargs["memory"] = MemoryInfo.model_validate(payload)
            elif comp == "memory_hardware":
                snap_kwargs["memory_hardware"] = AdvancedMemoryInfo.model_validate(payload)
            elif comp == "storage":
                snap_kwargs["storage"] = StorageInfo.model_validate(payload)
            elif comp == "gpu":
                snap_kwargs["gpu"] = GpuInfo.model_validate(payload)
            elif comp == "motherboard":
                snap_kwargs["motherboard"] = MotherboardInfo.model_validate(payload)
            elif comp == "bios":
                snap_kwargs["bios"] = BiosInfo.model_validate(payload)
            if comp not in inspected:
                inspected.append(comp)

    if base_snapshot is not None:
        merged_snap = base_snapshot.model_copy(update=snap_kwargs) if snap_kwargs else base_snapshot
        inspected_arg: Sequence[str] | None = None if full_snapshot_present else tuple(inspected)
    else:
        placeholder = _build_placeholder_snapshot(now_utc)
        merged_snap = placeholder.model_copy(update=snap_kwargs)
        inspected_arg = tuple(inspected)

    report, evidence = normalize_hardware_snapshot(merged_snap, inspected_components=inspected_arg)
    verified_evidence = merge_evidence_facts(evidence)
    capabilities = assess_capabilities(report, verified_evidence)
    return report, verified_evidence, capabilities


def _build_placeholder_snapshot(now_utc: datetime) -> HardwareSnapshot:
    return HardwareSnapshot(
        collected_at_utc=now_utc,
        environment=EnvironmentInfo(
            hostname="unknown",
            kernel_release="unknown",
            kernel_version="unknown",
            architecture="unknown",
            is_wsl=False,
            scope="unknown",
            scope_note="Not inspected in this request.",
        ),
        cpu=CpuInfo(
            architecture="unknown",
            model_name="unknown",
            logical_cpus=0,
            scope="unknown",
        ),
        memory=MemoryInfo(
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
        ),
        storage=StorageInfo(scope="unknown"),
    )


def filter_llm_context_facts(evidence: Sequence[EvidenceFact]) -> tuple[EvidenceFact, ...]:
    """Exclude hostnames and Windows host drive mount paths from LLM context & citations."""
    win_fs_prefixes: set[str] = set()
    for fact in evidence:
        if (
            fact.component == "storage"
            and fact.fact_id.endswith(".classification")
            and fact.value == "windows_host_drive"
        ):
            # Prefix e.g. "storage.fs.2."
            win_fs_prefixes.add(fact.fact_id[: -len("classification")])

    filtered: list[EvidenceFact] = []
    for fact in evidence:
        if fact.fact_id == "environment.hostname":
            continue
        if any(fact.fact_id.startswith(pref) for pref in win_fs_prefixes):
            continue
        if fact.component == "storage" and "/mnt/" in fact.attribute.lower():
            continue
        filtered.append(fact)
    return tuple(filtered)


def select_relevant_fact_ids(
    intent: QuestionIntent,
    evidence: Sequence[EvidenceFact],
) -> tuple[str, ...]:
    """Select verified EvidenceFact IDs relevant to the classified question topics."""
    safe_evidence = filter_llm_context_facts(evidence)
    if not safe_evidence:
        return ()
    if intent.topics:
        target_components = set(intent.topics)
        relevant = [f.fact_id for f in safe_evidence if f.component in target_components]
        if relevant:
            return tuple(relevant[:32])
    return tuple(f.fact_id for f in safe_evidence[:24])


def _expand_citations_with_sources(
    fact_ids: Sequence[str],
    by_id: dict[str, EvidenceFact],
) -> tuple[VerifiedFactCitation, ...]:
    """Expand cited fact IDs with their derived_from parent observations."""
    ordered_ids: list[str] = []
    seen: set[str] = set()

    def _visit(fid: str) -> None:
        if fid in seen or fid not in by_id:
            return
        seen.add(fid)
        fact = by_id[fid]
        for parent_id in fact.derived_from:
            _visit(parent_id)
        ordered_ids.append(fid)

    for fid in fact_ids:
        _visit(fid)

    citations: list[VerifiedFactCitation] = []
    for fid in ordered_ids:
        f = by_id[fid]
        citations.append(
            VerifiedFactCitation(
                fact_id=f.fact_id,
                component=f.component,
                attribute=f.attribute,
                value=f.value,
                unit=f.unit,
                fact_kind=f.fact_kind,
                derived_from=f.derived_from,
                scope=f.scope,
                availability_status=f.availability_status,
                source=f.source,
                observation_timestamp=f.observation_timestamp,
                limitations=f.limitations,
            )
        )
    return tuple(citations)


def _prose_has_unverified_device_claims(text: str | None) -> bool:
    """Reject LLM prose containing suspicious commands, secrets, or device numbers."""
    if not text:
        return False
    if _PROSE_SUSPICIOUS_CMD_RE.search(text) or _SENSITIVE_LEAK_RE.search(text):
        return True
    if _PROSE_DEVICE_CLAIM_RE.search(text):
        return True
    return False


def _render_component_facts(
    component: HardwareComponentName,
    report: NormalizedHardwareReport,
    intent: QuestionIntent,
) -> tuple[list[str], list[str], bool]:
    """Deterministically render verified hardware lines and required limitations for a component."""
    lines: list[str] = []
    limits: list[str] = []
    has_missing = False

    if component == "environment":
        env = report.environment
        if env.availability_status != "not_inspected":
            wsl_tag = f"WSL{env.wsl_version or ''}" if env.is_wsl else "Non-WSL Linux"
            lines.append(
                f"- Environment: {wsl_tag} (scope: {env.scope}, kernel: {env.kernel_release}, arch: {env.architecture})."
            )
            limits.extend(env.limitations)

    elif component == "cpu":
        cpu = report.cpu
        if cpu.availability_status != "not_inspected":
            parts = [f"model {cpu.model_name or 'unknown'}", f"arch {cpu.architecture or 'unknown'}"]
            if cpu.logical_cpus is not None:
                parts.append(f"{cpu.logical_cpus} logical CPUs")
            if cpu.cores_per_socket is not None:
                parts.append(f"{cpu.cores_per_socket} cores/socket")
            if cpu.threads_per_core is not None:
                parts.append(f"{cpu.threads_per_core} threads/core")
            if cpu.sockets is not None:
                parts.append(f"{cpu.sockets} socket(s)")
            if cpu.reported_frequency is not None and cpu.reported_frequency.mhz is not None:
                parts.append(f"reported frequency {cpu.reported_frequency.mhz:.2f} MHz")
            lines.append(f"- CPU ({cpu.scope}): " + ", ".join(parts) + ".")
            caches = [
                f"{lbl}={val}"
                for lbl, val in (
                    ("L1d", cpu.l1d_cache),
                    ("L1i", cpu.l1i_cache),
                    ("L2", cpu.l2_cache),
                    ("L3", cpu.l3_cache),
                )
                if val
            ]
            if caches:
                lines.append(f"- CPU Caches: {', '.join(caches)}.")
            if cpu.scope == "wsl_virtual_guest":
                limits.append(
                    "CPU topology reflects WSL2 virtual guest exposure; logical CPUs do not automatically verify physical core configuration on the host."
                )
            limits.extend(cpu.limitations)

    elif component == "memory":
        mem = report.memory
        if mem.availability_status != "not_inspected" and mem.total is not None and mem.available is not None:
            mem_label = "WSL guest memory" if mem.is_virtual_guest_memory else "System memory"
            lines.append(
                f"- {mem_label} ({mem.scope}): {mem.total.binary_gib:.2f} GiB total ({mem.total.raw_bytes} bytes), "
                f"{mem.available.binary_gib:.2f} GiB available ({mem.available.raw_bytes} bytes)"
                + (
                    f", utilization {mem.ram_utilization.percent:.1f}%."
                    if mem.ram_utilization and mem.ram_utilization.percent is not None
                    else "."
                )
            )
            if mem.swap_total is not None and mem.swap_used is not None:
                lines.append(
                    f"- Swap ({mem.scope}): {mem.swap_total.binary_gib:.2f} GiB total ({mem.swap_used.binary_gib:.2f} GiB used)."
                )
            if mem.is_virtual_guest_memory:
                limits.append(
                    "Reported memory reflects WSL2 guest VM allocation, NOT necessarily physical installed host RAM."
                )
            limits.extend(mem.limitations)

    elif component == "memory_hardware":
        mh = report.memory_hardware
        if mh.availability_status == "available":
            mod_parts: list[str] = []
            for mod in mh.modules:
                sz = f"{mod.size.binary_gib:.2f} GiB" if mod.size else "unknown size"
                mt = mod.memory_type or "unknown type"
                tr = f"{mod.transfer_rate.mts} MT/s" if mod.transfer_rate else "unknown transfer rate"
                mod_parts.append(f"{mod.slot or 'slot'}: {sz} {mt} @ {tr}")
            lines.append(
                f"- Physical RAM Hardware ({mh.scope}): {mh.slots_populated}/{mh.slots_total} slots populated"
                + (
                    f", max capacity {mh.max_capacity.binary_gib:.2f} GiB ({mh.max_capacity.raw_bytes} bytes)"
                    if mh.max_capacity is not None
                    else ""
                )
                + (f" [{'; '.join(mod_parts)}]." if mod_parts else ".")
            )
            limits.extend(mh.limitations)
        elif mh.availability_status != "not_inspected":
            has_missing = True
            reason = mh.unavailable_reason or "Physical SMBIOS RAM module and slot metadata unavailable."
            lines.append(f"- Physical RAM Hardware ({mh.scope}): unavailable ({reason}).")
            limits.append(reason)
            if intent.is_upgrade_question:
                limits.append(
                    "RAM upgrade compatibility (supported DDR generation, free DIMM slots, and maximum motherboard capacity) cannot be verified without physical SMBIOS/motherboard evidence."
                )

    elif component == "storage":
        st = report.storage
        if st.availability_status != "not_inspected":
            if st.block_devices:
                dev_strs = []
                for dev in st.block_devices[:6]:
                    tag = "virtual disk" if dev.is_virtual_disk else (dev.transport or "disk")
                    dev_strs.append(f"{dev.name}: {dev.size.binary_gib:.2f} GiB ({dev.size.raw_bytes} bytes, {tag})")
                lines.append(f"- Block Devices ({st.scope}): {'; '.join(dev_strs)}.")
            non_runtime_fs = [fs for fs in st.filesystems if fs.classification != "virtual_or_wsl_runtime"]
            for fs in non_runtime_fs[:6]:
                util_s = (
                    f", {fs.utilization.percent:.1f}% used"
                    if fs.utilization and fs.utilization.percent is not None
                    else ""
                )
                target_disp = "[windows_host_drive]" if fs.classification == "windows_host_drive" else fs.target
                lines.append(
                    f"- Filesystem {target_disp} [{fs.classification}]: {fs.size.binary_gib:.2f} GiB total, "
                    f"{fs.available.binary_gib:.2f} GiB available{util_s}."
                )
            if st.scope == "wsl_virtual_guest":
                limits.append(
                    "WSL2 virtual block storage capacity does NOT equal physical host SSD/NVMe hardware capacity."
                )
            limits.extend(st.limitations)

    elif component == "gpu":
        gpu = report.gpu
        if gpu.availability_status != "not_inspected":
            if gpu.physical_gpus:
                for g in gpu.physical_gpus:
                    vram_s = (
                        f", VRAM {g.reported_vram_mib} MiB ({g.vram_size.binary_gib:.2f} GiB)"
                        if g.reported_vram_mib is not None and g.vram_size is not None
                        else ""
                    )
                    drv_s = f", driver {g.driver}" + (f" {g.driver_version}" if g.driver_version else "") if g.driver else ""
                    lines.append(f"- Physical GPU ({g.scope}): {g.name}{vram_s}{drv_s}.")
            else:
                has_missing = True
                reason = gpu.unavailable_reason or "No physical GPU directly verified from Linux userspace."
                lines.append(f"- Physical GPU ({gpu.scope}): not verified ({reason}).")
                limits.append(
                    "An empty verified physical GPU list under WSL2 does not prove the physical machine has no GPU."
                )
            if gpu.virtual_or_paravirtual_adapters:
                names = ", ".join(v.name for v in gpu.virtual_or_paravirtual_adapters)
                lines.append(
                    f"- Virtual/Paravirtual Display Adapter ({gpu.scope}): {names} (NOT a physical GPU)."
                )
            if gpu.dxg_interface_present:
                lines.append("- GPU Paravirtualization Interface: /dev/dxg detected.")
                limits.append(
                    "/dev/dxg shows WSL2 GPU paravirtualization support is present, not which specific physical GPU model exists or whether a dedicated GPU is installed."
                )
            limits.extend(gpu.limitations)

    elif component == "motherboard":
        mb = report.motherboard
        if mb.availability_status == "available":
            parts = [p for p in (mb.manufacturer, mb.model, mb.version) if p]
            lines.append(f"- Motherboard ({mb.scope}): {' '.join(parts) or 'details partially available'}.")
            limits.extend(mb.limitations)
        elif mb.availability_status != "not_inspected":
            has_missing = True
            reason = mb.unavailable_reason or "Motherboard/baseboard DMI metadata unavailable."
            lines.append(f"- Motherboard ({mb.scope}): unavailable ({reason}).")
            limits.append(
                "Unavailable motherboard metadata (common in WSL2) does not mean the physical motherboard is absent."
            )

    elif component == "bios":
        bios = report.bios
        if bios.availability_status == "available":
            parts = [p for p in (bios.vendor, bios.version, bios.release_date) if p]
            lines.append(f"- BIOS/Firmware ({bios.scope}): {' '.join(parts) or 'details partially available'}.")
            limits.extend(bios.limitations)
        elif bios.availability_status != "not_inspected":
            has_missing = True
            reason = bios.unavailable_reason or "BIOS/UEFI DMI firmware metadata unavailable."
            lines.append(f"- BIOS/Firmware ({bios.scope}): unavailable ({reason}).")
            limits.append(
                "Unavailable BIOS/UEFI metadata (common in WSL2) does not prove firmware is absent."
            )

    return lines, limits, has_missing


def validate_and_render_answer(
    *,
    intent: QuestionIntent,
    plan: GroundedAnswerPlan | None,
    report: NormalizedHardwareReport,
    evidence: Sequence[EvidenceFact],
    capabilities: CapabilitySummary,
    is_deterministic_fallback: bool = False,
) -> tuple[AskAnswerStatus, str, tuple[VerifiedFactCitation, ...], tuple[HardwareScope, ...], tuple[str, ...], tuple[str, ...]]:
    """Strictly validate any LLM answer plan against verified evidence and render prose in Python."""
    warnings: list[str] = []
    if is_deterministic_fallback:
        warnings.append("Deterministic fallback rendering used (LLM planning failed or timed out).")

    # 1. Deterministic safety refusal
    if intent.is_refusal:
        reason = intent.refusal_reason or "Request violates HardwareGPT security or privacy boundaries."
        return (
            "refused",
            f"Refused: {reason}",
            (),
            (),
            ("No OS commands, privilege escalation, or sensitive identifier inspection was executed.",),
            tuple(warnings),
        )

    by_id = {f.fact_id: f for f in evidence}
    inspected_set = set(report.inspected_components)
    relevant_ids = select_relevant_fact_ids(intent, evidence)

    # 2. Pure general technical question with no device telemetry required
    if intent.is_general_tech_candidate and not inspected_set and (plan is None or plan.answer_kind == "general_technical"):
        explanation = None
        if plan and plan.general_explanation:
            if _prose_has_unverified_device_claims(plan.general_explanation):
                warnings.append("Rejected unsupported device-specific claims in LLM general_explanation.")
            else:
                explanation = sanitize_hardware_string(plan.general_explanation, max_len=600)
        if plan and plan.summary_note:
            if _prose_has_unverified_device_claims(plan.summary_note):
                warnings.append("Rejected unsupported device-specific claims in LLM summary_note.")
        body = explanation or (
            "This is a general technical question that does not depend on inspected device hardware measurements."
        )
        return (
            "answered",
            f"{body}\n\nNote: No device-specific hardware specifications are claimed in this general explanation.",
            (),
            (),
            ("General technical explanation only; no inspected host telemetry was cited.",),
            tuple(warnings),
        )

    # 3. Validate cited facts from plan (if any) and enforce relevance
    chosen_ids: tuple[str, ...] = relevant_ids
    if plan is not None and plan.cited_fact_ids:
        valid_cited = [fid for fid in plan.cited_fact_ids if fid in by_id]
        invalid_cited = [fid for fid in plan.cited_fact_ids if fid not in by_id]
        if invalid_cited:
            warnings.append(
                f"Rejected {len(invalid_cited)} non-existent or unverified fact_id reference(s) from model plan."
            )
        if valid_cited:
            if intent.topics:
                topic_set = set(intent.topics)
                on_topic = [fid for fid in valid_cited if by_id[fid].component in topic_set]
                if not on_topic and relevant_ids:
                    warnings.append(
                        "Model cited facts outside the question topic; substituted verified relevant evidence."
                    )
                    chosen_ids = relevant_ids
                else:
                    chosen_ids = tuple(dict.fromkeys([*on_topic, *relevant_ids]))[:32]
            else:
                chosen_ids = tuple(valid_cited[:32])

    # Handle conflicting observations explicitly in warnings
    conflict_facts = [f for f in evidence if f.fact_kind == "conflicting"]
    if conflict_facts:
        warnings.append(
            f"Detected {len(conflict_facts)} conflicting hardware observation(s); preserving all conflicting sources."
        )

    # If no tools ran and not general-tech, handle ambiguous or unavailable explicitly
    if not inspected_set:
        if intent.is_ambiguous_candidate or (plan and plan.answer_kind == "ambiguous"):
            return (
                "unavailable",
                "Please clarify which hardware component you want inspected (for example: CPU, guest RAM, "
                "physical RAM slots, storage, GPU, motherboard, or BIOS).",
                (),
                (),
                ("No hardware tools were executed because the question did not specify a clear component.",),
                tuple(warnings),
            )
        return (
            "unavailable",
            "No hardware inspection evidence was gathered for this request, so no device specifications can be reported.",
            (),
            (),
            ("No verified hardware observations available for this request.",),
            tuple(warnings),
        )

    # Determine components to render deterministically
    target_components: list[HardwareComponentName] = (
        [c for c in intent.topics if c in inspected_set] if intent.topics else list(report.inspected_components)
    )
    if not target_components:
        target_components = list(report.inspected_components)

    # If an upgrade question was asked and memory_hardware wasn't inspected even though memory was, note it explicitly
    extra_missing_upgrade = intent.is_upgrade_question and (
        "memory_hardware" not in inspected_set or report.memory_hardware.availability_status != "available"
    )

    body_lines: list[str] = []
    collected_limits: list[str] = []
    any_missing_data = False

    if intent.is_upgrade_question:
        if extra_missing_upgrade:
            any_missing_data = True
            body_lines.append(
                "Upgrade Compatibility Assessment: Cannot be confirmed from the available WSL2 evidence. "
                "Physical RAM module details, open DIMM slots, supported DDR type, and maximum motherboard capacity are unavailable."
            )
            collected_limits.append(
                "RAM upgrade compatibility requires verified physical motherboard and SMBIOS memory slot data, which are not accessible here."
            )
        else:
            mh = report.memory_hardware
            body_lines.append(
                f"Upgrade Compatibility Evidence: Verified {mh.slots_populated}/{mh.slots_total} slots populated"
                + (
                    f" with maximum reported capacity {mh.max_capacity.binary_gib:.2f} GiB."
                    if mh.max_capacity is not None
                    else "."
                )
            )

    for comp in target_components:
        comp_lines, comp_limits, comp_missing = _render_component_facts(comp, report, intent)
        body_lines.extend(comp_lines)
        for lim in comp_limits:
            if lim and lim not in collected_limits:
                collected_limits.append(lim)
        if comp_missing:
            any_missing_data = True

    if conflict_facts:
        for cf in conflict_facts[:4]:
            body_lines.append(
                f"- Conflicting Evidence ({cf.component}.{cf.attribute}, {cf.scope}): {'; '.join(cf.conflict_details)}."
            )

    # Structural grounding policy: when device telemetry was inspected, render 100%
    # deterministically from verified evidence & templates without appending untrusted model prose.
    if plan is not None:
        if plan.general_explanation:
            if _prose_has_unverified_device_claims(plan.general_explanation):
                warnings.append(
                    "Rejected model general_explanation containing unverified device-specific claims or commands."
                )
            else:
                warnings.append(
                    "Suppressed model free-text general_explanation on device telemetry response to enforce deterministic grounding."
                )
        if plan.summary_note:
            if _prose_has_unverified_device_claims(plan.summary_note):
                warnings.append(
                    "Rejected model summary_note containing unverified device-specific claims or commands."
                )
            else:
                warnings.append(
                    "Suppressed model free-text summary_note on device telemetry response to enforce deterministic grounding."
                )

    citations = _expand_citations_with_sources(chosen_ids, by_id)
    scopes = tuple(dict.fromkeys(c.scope for c in citations if c.scope != "unknown"))

    # Add uninspected limitations if requested topics weren't all inspected
    for topic in intent.topics:
        if topic not in inspected_set:
            any_missing_data = True
            collected_limits.append(f"Component '{topic}' was not inspected during this request.")

    # Also examine CapabilitySummary for requested topics
    cap_map = {
        "cpu": ("cpu_inspection",),
        "memory": ("guest_memory_inspection",),
        "memory_hardware": ("physical_ram_modules", "max_ram_capacity"),
        "storage": ("storage_inspection",),
        "gpu": ("gpu_detection", "physical_gpu_identification", "gpu_memory_inspection"),
        "motherboard": ("motherboard_identification",),
        "bios": ("bios_inspection",),
    }
    relevant_cap_ids = {cid for t in target_components for cid in cap_map.get(t, ())}
    for cap in capabilities.capabilities:
        if cap.capability_id in relevant_cap_ids and cap.availability_status in ("unavailable", "partial", "unknown"):
            if cap.unavailable_reason and cap.unavailable_reason not in collected_limits:
                collected_limits.append(cap.unavailable_reason)

    status: AskAnswerStatus = "partial" if any_missing_data else "answered"
    if not body_lines:
        status = "unavailable"
        body_lines.append("Requested hardware information is unavailable in the current environment.")

    if collected_limits:
        body_lines.append("\nLimitations & Hardware Scope:")
        for lim in collected_limits[:8]:
            body_lines.append(f"- {lim}")

    return (
        status,
        "\n".join(body_lines),
        citations,
        scopes,
        tuple(collected_limits[:12]),
        tuple(warnings),
    )
