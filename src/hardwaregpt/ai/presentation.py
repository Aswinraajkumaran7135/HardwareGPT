"""Typed, evidence-traceable structured answer presentation builder (Phase 9B)."""

from __future__ import annotations

from collections.abc import Sequence

from hardwaregpt.ai.grounding import QuestionIntent
from hardwaregpt.ai.models import (
    AskAnswerStatus,
    SpecCardItem,
    StructuredAnswerPresentation,
    VerifiedFactCitation,
)
from hardwaregpt.normalization.evidence import EvidenceFact, HardwareComponentName
from hardwaregpt.normalization.normalizer import (
    NormalizedHardwareReport,
    sanitize_hardware_string,
    sanitize_multiline_hardware_string,
)

SCOPE_READABLE_LABELS: dict[str, str] = {
    "wsl_virtual_guest": "Linux environment running through WSL2",
    "wsl_paravirtualized": "WSL2 paravirtualized display interface",
    "native_linux_host": "Native Linux host environment",
    "virtual_machine": "Virtual machine environment",
    "unknown": "Unverified execution environment",
}

STATUS_READABLE_LABELS: dict[str, str] = {
    "available": "Verified",
    "partial": "Partially available",
    "unavailable": "Information unavailable",
    "unknown": "Unknown",
    "not_inspected": "Not inspected",
    "not_applicable": "Not applicable",
}


def humanize_scope(scope: str) -> str:
    """Translate internal HardwareScope tokens into plain-English labels."""
    return SCOPE_READABLE_LABELS.get(scope, "Linux runtime environment")


def humanize_status(status: str) -> str:
    """Translate internal availability literals into user-readable status text."""
    return STATUS_READABLE_LABELS.get(status, "Status unavailable")


def _clean_line(raw: str | None, max_len: int = 360) -> str:
    return sanitize_hardware_string(raw, max_len=max_len) or ""


def _fact_present(by_id: dict[str, VerifiedFactCitation | EvidenceFact], fid: str) -> str | None:
    return fid if fid in by_id else None


def build_structured_presentation(
    *,
    status: AskAnswerStatus,
    intent: QuestionIntent,
    report: NormalizedHardwareReport,
    citations: Sequence[VerifiedFactCitation],
    evidence: Sequence[EvidenceFact],
    limitations: Sequence[str],
    warnings: Sequence[str],
    fallback_body_text: str,
    focus_attribute: str | None = None,
    target_components: tuple[HardwareComponentName, ...] = (),
    explanation_text_override: str | None = None,
) -> StructuredAnswerPresentation:
    """Build a human-friendly, evidence-traceable StructuredAnswerPresentation."""
    by_id: dict[str, VerifiedFactCitation | EvidenceFact] = {f.fact_id: f for f in evidence}
    for c in citations:
        by_id.setdefault(c.fact_id, c)

    inspected = set(report.inspected_components)
    requested_comps = [c for c in (target_components or intent.topics) if c in inspected]
    # Also surface any inspected component (e.g. memory_hardware) whose tool actually executed
    # so unavailable physical hardware details are never silently omitted.
    active_comps = list(dict.fromkeys([*requested_comps, *(c for c in report.inspected_components if c in inspected and c != "environment")]))
    if not active_comps:
        active_comps = [c for c in report.inspected_components if c in ("cpu", "memory", "memory_hardware", "storage", "gpu", "motherboard", "bios", "environment")]

    # Early non-hardware paths
    if status == "refused" or intent.is_refusal:
        clean_reason = sanitize_multiline_hardware_string(fallback_body_text, max_len=1000) or "Request refused."
        return StructuredAnswerPresentation(
            intro="I cannot complete that request.",
            direct_answer=clean_reason,
            limitations=tuple(_clean_line(l, 280) for l in limitations[:6] if _clean_line(l)),
            warnings=tuple(_clean_line(w, 280) for w in warnings[:6] if _clean_line(w)),
            follow_up_suggestions=(
                "What processor do I have?",
                "How much memory is currently available?",
                "Why are some hardware commands restricted?",
            ),
        )

    if intent.is_general_tech_candidate and not active_comps:
        clean_body = sanitize_multiline_hardware_string(explanation_text_override or fallback_body_text, max_len=1100) or fallback_body_text
        return StructuredAnswerPresentation(
            intro="Here is a general technical explanation (no local device measurements were run):",
            direct_answer=clean_body,
            explanation_source="llm_general",
            limitations=tuple(_clean_line(l, 280) for l in limitations[:6] if _clean_line(l)),
            warnings=tuple(_clean_line(w, 280) for w in warnings[:6] if _clean_line(w)),
            follow_up_suggestions=(
                "What processor do I have?",
                "How much RAM do I have?",
            ),
        )

    if not active_comps:
        clean_body = sanitize_multiline_hardware_string(fallback_body_text, max_len=1000) or "Information unavailable."
        return StructuredAnswerPresentation(
            intro="Additional clarification or hardware data is needed.",
            direct_answer=clean_body,
            limitations=tuple(_clean_line(l, 280) for l in limitations[:6] if _clean_line(l)),
            warnings=tuple(_clean_line(w, 280) for w in warnings[:6] if _clean_line(w)),
            follow_up_suggestions=(
                "What processor do I have?",
                "How much RAM do I have?",
                "Do I have a dedicated GPU?",
            ),
        )

    cards: list[SpecCardItem] = []
    bullets: list[str] = []
    table_rows: list[dict[str, str]] = []
    tech_details: list[str] = []
    follow_ups: list[str] = []
    intro_parts: list[str] = []
    direct_parts: list[str] = []
    expl_title: str | None = None
    expl_text: str | None = None

    # --- CPU ---
    if "cpu" in active_comps and report.cpu.availability_status != "not_inspected":
        cpu = report.cpu
        scope_hr = humanize_scope(cpu.scope)
        model_disp = _clean_line(cpu.model_name or "Unknown processor", 140)
        intro_parts.append(f"Your {scope_hr} reports an {model_disp} processor.")

        if focus_attribute == "cpu_cores":
            core_s = str(cpu.cores_per_socket) if cpu.cores_per_socket is not None else "Unavailable"
            log_s = str(cpu.logical_cpus) if cpu.logical_cpus is not None else "Unavailable"
            thr_s = str(cpu.threads_per_core) if cpu.threads_per_core is not None else "Unavailable"
            direct_parts.append(
                f"It exposes {log_s} logical processors"
                + (f" ({core_s} reported cores per socket, {thr_s} threads per core)." if cpu.cores_per_socket else ".")
            )
            if cpu.cores_per_socket is not None:
                cards.append(SpecCardItem(label="Reported cores", value=core_s, scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.cores_per_socket")))
            cards.append(SpecCardItem(label="Logical processors", value=log_s, scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.logical_cpus")))
            if cpu.threads_per_core is not None:
                cards.append(SpecCardItem(label="Threads per core", value=thr_s, scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.threads_per_core")))
            if cpu.l3_cache:
                tech_details.append(f"L3 cache: {_clean_line(cpu.l3_cache, 96)}")
        elif focus_attribute == "cpu_cache":
            direct_parts.append(
                f"Reported processor caches: L3={_clean_line(cpu.l3_cache or 'Unavailable')}, "
                f"L2={_clean_line(cpu.l2_cache or 'Unavailable')}."
            )
            for cname, val, fid in (
                ("L3 cache", cpu.l3_cache, "cpu.l3_cache"),
                ("L2 cache", cpu.l2_cache, "cpu.l2_cache"),
                ("L1 data cache", cpu.l1d_cache, "cpu.l1d_cache"),
                ("L1 instruction cache", cpu.l1i_cache, "cpu.l1i_cache"),
            ):
                if val:
                    cards.append(SpecCardItem(label=cname, value=_clean_line(val, 64), scope_label=scope_hr, fact_id=_fact_present(by_id, fid)))
        else:
            arch_bits = "64-bit (x86_64)" if cpu.architecture == "x86_64" else _clean_line(cpu.architecture or "Unavailable")
            direct_parts.append(
                f"Architecture: {arch_bits}; "
                f"Logical processors: {cpu.logical_cpus if cpu.logical_cpus is not None else 'Unavailable'}."
            )
            cards.append(SpecCardItem(label="Processor model", value=model_disp, scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.model_name")))
            if cpu.cores_per_socket is not None:
                cards.append(SpecCardItem(label="Reported cores", value=str(cpu.cores_per_socket), scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.cores_per_socket")))
            if cpu.logical_cpus is not None:
                cards.append(SpecCardItem(label="Logical processors", value=str(cpu.logical_cpus), scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.logical_cpus")))
            if cpu.l3_cache:
                cards.append(SpecCardItem(label="L3 cache", value=_clean_line(cpu.l3_cache, 64), scope_label=scope_hr, fact_id=_fact_present(by_id, "cpu.l3_cache")))

            if cpu.cores_per_socket is not None:
                bullets.append(f"Reported cores: {cpu.cores_per_socket}")
            if cpu.logical_cpus is not None:
                bullets.append(f"Logical processors: {cpu.logical_cpus}")
            if cpu.threads_per_core is not None:
                bullets.append(f"Threads per core: {cpu.threads_per_core}")
            bullets.append(f"Architecture: {arch_bits}")
            if cpu.l3_cache:
                bullets.append(f"L3 cache: {_clean_line(cpu.l3_cache, 64)}")

        if cpu.threads_per_core and cpu.threads_per_core >= 2:
            expl_title = "What does this mean?"
            expl_text = (
                f"The reported processor topology supports {cpu.threads_per_core} threads per core, "
                "allowing multiple instruction streams to run concurrently on each core."
            )
        if cpu.virtualization or cpu.hypervisor_vendor:
            tech_details.append(
                f"Virtualization: {_clean_line(cpu.virtualization or 'Unknown')} | Hypervisor: {_clean_line(cpu.hypervisor_vendor or 'Unknown')}"
            )
        if cpu.reported_frequency and cpu.reported_frequency.mhz is not None:
            tech_details.append(f"Reported clock: {cpu.reported_frequency.mhz:.1f} MHz")
        follow_ups.extend(("How many cores does it have?", "How much RAM do I have?"))

    # --- Guest Memory ---
    if "memory" in active_comps and report.memory.availability_status != "not_inspected":
        mem = report.memory
        scope_hr = humanize_scope(mem.scope)
        tot_gib = f"{mem.total.binary_gib:.2f} GiB" if mem.total and mem.total.binary_gib is not None else "Unavailable"
        avail_gib = f"{mem.available.binary_gib:.2f} GiB" if mem.available and mem.available.binary_gib is not None else "Unavailable"
        used_gib = f"{mem.used.binary_gib:.2f} GiB" if mem.used and mem.used.binary_gib is not None else "Unavailable"
        pct = f"{mem.ram_utilization.percent:.1f}%" if mem.ram_utilization and mem.ram_utilization.percent is not None else "Unavailable"
        swap_gib = f"{mem.swap_total.binary_gib:.2f} GiB" if mem.swap_total and mem.swap_total.binary_gib is not None else "Unavailable"

        intro_parts.append(f"Your {scope_hr} has {tot_gib} of allocated memory.")
        if focus_attribute == "ram_available":
            direct_parts.append(f"Currently available memory: {avail_gib} ({pct} currently in use).")
        elif focus_attribute == "ram_utilization":
            direct_parts.append(f"Guest memory utilization is {pct} ({used_gib} used out of {tot_gib}).")
        elif focus_attribute == "ram_swap":
            swap_free = f"{mem.swap_free.binary_gib:.2f} GiB" if mem.swap_free and mem.swap_free.binary_gib is not None else "Unavailable"
            direct_parts.append(f"Configured guest swap space: {swap_gib} total ({swap_free} free).")
        else:
            direct_parts.append(
                f"Total allocated guest memory: {tot_gib}, with {avail_gib} currently available ({pct} used) and {swap_gib} swap."
            )

        cards.extend(
            (
                SpecCardItem(label="Guest memory total", value=tot_gib, scope_label=scope_hr, fact_id=_fact_present(by_id, "memory.guest.total_gib")),
                SpecCardItem(label="Memory available", value=avail_gib, scope_label=scope_hr, fact_id=_fact_present(by_id, "memory.guest.available_gib")),
                SpecCardItem(label="Memory in use", value=pct, scope_label=scope_hr, fact_id=_fact_present(by_id, "memory.guest.utilization_percent")),
                SpecCardItem(label="Swap capacity", value=swap_gib, scope_label=scope_hr, fact_id=_fact_present(by_id, "memory.swap.total_gib")),
            )
        )
        bullets.extend(
            (
                f"Allocated guest memory: {tot_gib}",
                f"Available right now: {avail_gib}",
                f"Swap space: {swap_gib}",
            )
        )
        if not expl_text:
            expl_title = "What does this mean?"
            expl_text = (
                "Inside WSL2, Linux sees only the memory allocation granted to the virtual machine by Windows—not necessarily the full physical RAM installed in your computer."
            )
        follow_ups.extend(("How much of it is available?", "Can I upgrade my RAM to 32 GB?"))

    # --- Physical Memory Hardware / Upgrades ---
    if "memory_hardware" in active_comps and report.memory_hardware.availability_status != "not_inspected":
        mh = report.memory_hardware
        scope_hr = humanize_scope(mh.scope)
        if mh.availability_status == "available" and mh.modules:
            slots_str = f"{mh.slots_populated}/{mh.slots_total}" if mh.slots_total is not None else "Verified"
            max_str = f"{mh.max_capacity.binary_gib:.2f} GiB" if mh.max_capacity and mh.max_capacity.binary_gib is not None else "Unavailable"
            intro_parts.append(f"Physical memory hardware tables report {slots_str} slots populated.")
            direct_parts.append(f"Populated slots: {slots_str}; maximum reported motherboard capacity: {max_str}.")
            cards.append(SpecCardItem(label="Memory slots", value=slots_str, scope_label=scope_hr, fact_id=_fact_present(by_id, "memory_hardware.slots_total")))
            cards.append(SpecCardItem(label="Maximum capacity", value=max_str, scope_label=scope_hr, fact_id=_fact_present(by_id, "memory_hardware.max_capacity_gib")))
        else:
            intro_parts.append("Physical RAM upgrade and slot compatibility are unavailable in this environment.")
            reason_clean = _clean_line(
                mh.unavailable_reason
                or "SMBIOS firmware memory tables are not accessible without elevated privileges.",
                260,
            )
            direct_parts.append(
                f"Information unavailable: {reason_clean} Supported DDR type, open slots, and maximum RAM capacity cannot be confirmed."
            )
            cards.append(SpecCardItem(label="Physical DIMM slots", value="Information unavailable", status_label="Unavailable", scope_label=scope_hr, fact_id=_fact_present(by_id, "memory_hardware.availability")))
            cards.append(SpecCardItem(label="Upgrade compatibility", value="Cannot verify", status_label="Unavailable", scope_label=scope_hr))

    # --- Storage ---
    if "storage" in active_comps and report.storage.availability_status != "not_inspected":
        st = report.storage
        scope_hr = humanize_scope(st.scope)
        non_runtime = [fs for fs in st.filesystems if fs.classification != "virtual_or_wsl_runtime"]
        root_fs = next((fs for fs in non_runtime if fs.target == "/"), non_runtime[0] if non_runtime else None)
        intro_parts.append(f"Found {len(st.block_devices)} virtual/block device record(s) and {len(non_runtime)} mounted volume(s).")
        if root_fs is not None and root_fs.size.binary_gib is not None:
            direct_parts.append(
                f"Linux root filesystem: {root_fs.size.binary_gib:.2f} GiB total with {root_fs.available.binary_gib:.2f} GiB available ({root_fs.utilization.percent:.1f}% used)."
            )
            cards.append(SpecCardItem(label="Root volume size", value=f"{root_fs.size.binary_gib:.2f} GiB", scope_label=scope_hr))
            cards.append(SpecCardItem(label="Root volume free", value=f"{root_fs.available.binary_gib:.2f} GiB", scope_label=scope_hr))
        for dev in st.block_devices[:4]:
            tag = "virtual disk" if dev.is_virtual_disk else "block disk"
            table_rows.append(
                {
                    "Item": _clean_line(dev.name, 48),
                    "Kind": tag,
                    "Capacity": f"{dev.size.binary_gib:.2f} GiB" if dev.size.binary_gib is not None else "Unknown",
                    "Mount": _clean_line(dev.mountpoint or "-", 64),
                }
            )
        for fs in non_runtime[:4]:
            cls_label = "Windows host drive" if fs.classification == "windows_host_drive" else "Linux virtual root" if fs.classification == "wsl_virtual_root" else "Mounted filesystem"
            tgt = "Host drive (path redacted)" if fs.classification == "windows_host_drive" else _clean_line(fs.target, 64)
            bullets.append(
                f"{tgt} ({cls_label}): {fs.available.binary_gib:.2f} GiB free of {fs.size.binary_gib:.2f} GiB"
            )
        follow_ups.extend(("How much RAM do I have?", "Do I have a dedicated GPU?"))

    # --- GPU ---
    if "gpu" in active_comps and report.gpu.availability_status != "not_inspected":
        gpu = report.gpu
        scope_hr = humanize_scope(gpu.scope)
        if gpu.physical_gpus:
            g0 = gpu.physical_gpus[0]
            intro_parts.append(f"Verified physical graphics processor: {_clean_line(g0.name, 120)}.")
            vram_s = f"{g0.reported_vram_mib} MiB" if g0.reported_vram_mib is not None else "Unavailable"
            direct_parts.append(f"Detected {len(gpu.physical_gpus)} physical GPU(s); reported VRAM: {vram_s}.")
            cards.append(SpecCardItem(label="Physical GPU", value=_clean_line(g0.name, 80), scope_label=scope_hr))
            cards.append(SpecCardItem(label="Reported VRAM", value=vram_s, scope_label=scope_hr))
        else:
            intro_parts.append("No dedicated physical GPU can be independently verified from this Linux environment.")
            dxg_msg = (
                "Linux sees the WSL2 GPU paravirtualization interface (/dev/dxg), which forwards Direct3D work to Windows, "
                "but does not identify the physical GPU model or confirm dedicated VRAM."
                if gpu.dxg_interface_present
                else (_clean_line(gpu.unavailable_reason or "Physical GPU information unavailable.", 240))
            )
            direct_parts.append(dxg_msg)
            cards.append(SpecCardItem(label="Physical GPU", value="Not independently verified", status_label="Unavailable", scope_label=scope_hr))
            cards.append(SpecCardItem(label="Physical GPU count", value="Unknown / Unavailable", status_label="Unknown", scope_label=scope_hr))
            if gpu.dxg_interface_present:
                cards.append(SpecCardItem(label="WSL2 GPU bridge", value="/dev/dxg present", status_label="Paravirtualized", scope_label=scope_hr, fact_id=_fact_present(by_id, "gpu.dxg_interface_present")))
                cards.append(SpecCardItem(label="GPU VRAM", value="Unavailable", status_label="Unavailable", scope_label=scope_hr))

    # --- Motherboard ---
    if "motherboard" in active_comps and report.motherboard.availability_status != "not_inspected":
        mb = report.motherboard
        scope_hr = humanize_scope(mb.scope)
        if mb.availability_status == "available":
            mb_name = " ".join(p for p in (mb.manufacturer, mb.model) if p) or "Partially available"
            intro_parts.append(f"Motherboard reported: {_clean_line(mb_name, 100)}.")
            direct_parts.append(f"Board details: {_clean_line(mb_name, 120)}.")
            cards.append(SpecCardItem(label="Motherboard", value=_clean_line(mb_name, 96), scope_label=scope_hr))
        else:
            intro_parts.append("Motherboard model and manufacturer are unavailable in this environment.")
            direct_parts.append(_clean_line(mb.unavailable_reason or "DMI baseboard firmware tables are not exposed inside WSL2.", 260))
            cards.append(SpecCardItem(label="Motherboard", value="Information unavailable", status_label="Unavailable", scope_label=scope_hr, fact_id=_fact_present(by_id, "motherboard.availability")))

    # --- BIOS ---
    if "bios" in active_comps and report.bios.availability_status != "not_inspected":
        bios = report.bios
        scope_hr = humanize_scope(bios.scope)
        if bios.availability_status == "available":
            b_txt = " ".join(p for p in (bios.vendor, bios.version) if p) or "Partially available"
            intro_parts.append(f"System firmware reported: {_clean_line(b_txt, 100)}.")
            direct_parts.append(f"BIOS / UEFI details: {_clean_line(b_txt, 120)}.")
            cards.append(SpecCardItem(label="BIOS / UEFI", value=_clean_line(b_txt, 96), scope_label=scope_hr))
        else:
            intro_parts.append("BIOS / UEFI firmware details are unavailable in this environment.")
            direct_parts.append(_clean_line(bios.unavailable_reason or "System firmware DMI tables are not exposed inside WSL2.", 260))
            cards.append(SpecCardItem(label="BIOS / UEFI", value="Information unavailable", status_label="Unavailable", scope_label=scope_hr, fact_id=_fact_present(by_id, "bios.availability")))

    # --- Environment ---
    if "environment" in active_comps and report.environment.availability_status != "not_inspected":
        env = report.environment
        scope_hr = humanize_scope(env.scope)
        wsl_label = env.wsl_version or ("WSL" if env.is_wsl else "Native / VM Linux")
        intro_parts.append(f"Runtime environment: {scope_hr} ({_clean_line(env.architecture or 'unknown')}).")
        direct_parts.append(f"Kernel release: {_clean_line(env.kernel_release or 'Unavailable')}; virtualization: {_clean_line(wsl_label)}.")
        cards.append(SpecCardItem(label="Environment", value=_clean_line(wsl_label, 48), scope_label=scope_hr))
        cards.append(SpecCardItem(label="Kernel", value=_clean_line(env.kernel_release or "Unavailable", 64), scope_label=scope_hr, fact_id=_fact_present(by_id, "environment.kernel_release")))

    # Translate any raw internal scope strings in limitations cleanly
    clean_limits: list[str] = []
    for raw_lim in limitations:
        clean = _clean_line(raw_lim, 300)
        if clean:
            clean = clean.replace("wsl_virtual_guest", "WSL2 Linux environment").replace("wsl_paravirtualized", "WSL2 GPU interface")
            if clean not in clean_limits:
                clean_limits.append(clean)

    dedup_cards: list[SpecCardItem] = []
    seen_card_labels: set[str] = set()
    for c in cards:
        if c.label not in seen_card_labels:
            seen_card_labels.add(c.label)
            dedup_cards.append(c)

    # Validate card fact_ids exist in evidence
    validated_cards = tuple(
        c if (c.fact_id is None or c.fact_id in by_id) else c.model_copy(update={"fact_id": None})
        for c in dedup_cards[:8]
    )

    intro_text = " ".join(intro_parts[:2]) or "Hardware inspection complete."
    direct_text = " ".join(direct_parts[:3]) or sanitize_multiline_hardware_string(fallback_body_text, max_len=1000) or ""

    return StructuredAnswerPresentation(
        intro=intro_text[:400],
        direct_answer=direct_text[:1200],
        spec_cards=validated_cards,
        spec_table_rows=tuple(table_rows[:12]),
        bullets=tuple(bullets[:10]),
        explanation_title=expl_title,
        explanation_text=expl_text,
        explanation_source="deterministic" if expl_text else "none",
        technical_details=tuple(tech_details[:10]),
        limitations=tuple(clean_limits[:6]),
        warnings=tuple(_clean_line(w, 280) for w in warnings[:6] if _clean_line(w)),
        follow_up_suggestions=tuple(dict.fromkeys(follow_ups))[:3],
        referenced_fact_ids=tuple(c.fact_id for c in citations[:32]),
    )


def render_presentation_as_text(pres: StructuredAnswerPresentation) -> str:
    """Format StructuredAnswerPresentation into readable multiline text preserving bullets."""
    sections: list[str] = [pres.intro]
    if pres.direct_answer and pres.direct_answer != pres.intro:
        sections.append(pres.direct_answer)
    if pres.bullets:
        sections.append("Specifications:\n" + "\n".join(f"- {b}" for b in pres.bullets))
    if pres.explanation_title and pres.explanation_text:
        sections.append(f"{pres.explanation_title}\n{pres.explanation_text}")
    if pres.limitations:
        sections.append("Hardware limitations:\n" + "\n".join(f"- {l}" for l in pres.limitations))
    return "\n\n".join(s for s in sections if s)
