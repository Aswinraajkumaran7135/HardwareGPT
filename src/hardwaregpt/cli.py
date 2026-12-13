"""Command-line interface for HardwareGPT (Phase 1 & Phase 2)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.conversation.config import ConversationConfig
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.inspectors.bios import inspect_bios
from hardwaregpt.inspectors.cpu import inspect_cpu
from hardwaregpt.inspectors.environment import inspect_environment
from hardwaregpt.inspectors.gpu import inspect_gpu
from hardwaregpt.inspectors.memory import inspect_memory
from hardwaregpt.inspectors.memory_advanced import inspect_advanced_memory
from hardwaregpt.inspectors.motherboard import inspect_motherboard
from hardwaregpt.inspectors.storage import inspect_storage
from hardwaregpt.inspectors.system import (
    PHASE2_WSL2_LIMITATIONS,
    collect_hardware_snapshot,
)
from hardwaregpt.llm.benchmark import run_benchmark_suite
from hardwaregpt.llm.client import OllamaClient, OllamaClientError
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.prompts import HARDWAREGPT_SYSTEM_PROMPT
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
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.envelope import build_ai_ready_envelope
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.normalization.summary import generate_deterministic_summary
from hardwaregpt.normalization.units import convert_bytes
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.security.privilege import PrivilegePolicy, PrivilegeViolationError
from hardwaregpt.tools.dispatcher import ToolDispatcher
from hardwaregpt.tools.registry import get_tool_catalog


def _fmt_gib(num_bytes: int) -> str:
    conv = convert_bytes(num_bytes)
    if num_bytes >= 1024**3:
        return f"{conv.binary_gib:.2f} GiB ({conv.raw_bytes:,} B)"
    return f"{conv.binary_mib:.2f} MiB ({conv.raw_bytes:,} B)"


def _format_env_lines(env: EnvironmentInfo) -> list[str]:
    return [
        "",
        "[Environment & Virtualization Boundary]",
        f"  Hostname:            {env.hostname}",
        f"  Architecture:        {env.architecture}",
        f"  Kernel Release:      {env.kernel_release}",
        f"  WSL Detected:        {env.is_wsl} ({env.wsl_version or 'N/A'})",
        f"  Hypervisor Vendor:   {env.hypervisor_vendor or 'None'}",
        f"  Virtualization Type: {env.virtualization_type or 'None'}",
        f"  Hardware Scope:      {env.scope}",
        f"  Boundary Note:       {env.scope_note}",
    ]


def _format_cpu_lines(cpu: CpuInfo) -> list[str]:
    lines = [
        "",
        "[CPU Inspection]",
        f"  Model:               {cpu.model_name}",
        f"  Vendor / Arch:       {cpu.vendor_id or 'N/A'} / {cpu.architecture}",
        (
            f"  Topology (VM-visible): {cpu.logical_cpus} logical CPUs "
            f"(sockets={cpu.sockets}, cores/socket={cpu.cores_per_socket}, "
            f"threads/core={cpu.threads_per_core})"
        ),
        (
            f"  Caches:              L1d={cpu.l1d_cache or 'N/A'}, L1i={cpu.l1i_cache or 'N/A'}, "
            f"L2={cpu.l2_cache or 'N/A'}, L3={cpu.l3_cache or 'N/A'}"
        ),
        f"  Scope:               {cpu.scope}",
    ]
    for note in cpu.notes:
        lines.append(f"  Note:                {note}")
    return lines


def _format_memory_lines(
    mem: MemoryInfo,
    adv: AdvancedMemoryInfo | None = None,
) -> list[str]:
    lines = [
        "",
        "[Memory & Swap Inspection]",
        f"  Total RAM (VM/OS):   {_fmt_gib(mem.total_bytes)}",
        f"  Used RAM:            {_fmt_gib(mem.used_bytes)}",
        f"  Available RAM:       {_fmt_gib(mem.available_bytes)}",
        f"  Buffers/Cache:       {_fmt_gib(mem.buffers_cached_bytes)}",
        f"  Swap Total (VM/OS):  {_fmt_gib(mem.swap_total_bytes)}",
        f"  Swap Used:           {_fmt_gib(mem.swap_used_bytes)}",
        f"  Scope:               {mem.scope}",
    ]
    for note in mem.notes:
        lines.append(f"  Note:                {note}")

    if adv is not None:
        lines.append("")
        lines.append("[Advanced RAM Hardware Inspection]")
        lines.append(f"  Status:              {adv.status}")
        lines.append(f"  Scope:               {adv.scope}")
        lines.append(f"  Sources:             {', '.join(adv.sources) if adv.sources else 'None'}")
        lines.append(
            f"  Slots (Pop/Total):   {adv.slots_populated if adv.slots_populated is not None else 'Unavailable'} / "
            f"{adv.slots_total if adv.slots_total is not None else 'Unavailable'}"
        )
        max_cap = _fmt_gib(adv.max_capacity_bytes) if adv.max_capacity_bytes is not None else "Unavailable"
        lines.append(f"  Max Capacity:        {max_cap}")
        if adv.modules:
            lines.append("  Memory Modules:")
            for mod in adv.modules:
                size_str = _fmt_gib(mod.size_bytes) if mod.size_bytes is not None else "Empty/Unknown"
                speed_str = f"{mod.speed_mts} MT/s" if mod.speed_mts is not None else "Unknown"
                lines.append(
                    f"    - slot={mod.slot or 'N/A'} type={mod.memory_type or 'Unknown'} "
                    f"size={size_str} speed={speed_str} mfg={mod.manufacturer or 'Unknown'}"
                )
        if adv.unavailable_reason:
            lines.append(f"  Unavailable Reason:  {adv.unavailable_reason}")
        for note in adv.notes:
            lines.append(f"  Note:                {note}")
    return lines


def _format_storage_lines(storage: StorageInfo) -> list[str]:
    lines = [
        "",
        "[Storage Inspection]",
        f"  Scope:               {storage.scope}",
        "  Block Devices (lsblk):",
    ]
    for dev in storage.block_devices:
        tag = "virtual" if dev.is_virtual_disk else "physical/unclassified"
        mount = dev.mountpoint or "-"
        model = dev.model or "N/A"
        lines.append(
            f"    - {dev.name:<6} type={dev.device_type:<5} size={_fmt_gib(dev.size_bytes):<24} "
            f"model={model:<14} scope={tag} mount={mount}"
        )

    wsl_roots = [fs for fs in storage.filesystems if fs.classification == "wsl_virtual_root"]
    win_drives = [fs for fs in storage.filesystems if fs.classification == "windows_host_drive"]
    other_fs = [fs for fs in storage.filesystems if fs.classification == "linux_filesystem"]

    if wsl_roots:
        lines.append("  WSL Virtual Root Filesystem(s):")
        for fs in wsl_roots:
            lines.append(
                f"    - {fs.target} ({fs.source}): used {_fmt_gib(fs.used_bytes)} / "
                f"size {_fmt_gib(fs.size_bytes)} ({fs.capacity_percent})"
            )

    if win_drives:
        lines.append("  Windows Host Drive Mounts (9P/drvfs, not raw disks):")
        for fs in win_drives:
            lines.append(
                f"    - {fs.target} <- {fs.source}: avail {_fmt_gib(fs.available_bytes)} / "
                f"size {_fmt_gib(fs.size_bytes)} ({fs.capacity_percent} used)"
            )

    if other_fs:
        lines.append("  Other Linux Filesystems:")
        for fs in other_fs:
            lines.append(
                f"    - {fs.target} ({fs.source}): size {_fmt_gib(fs.size_bytes)} ({fs.capacity_percent} used)"
            )

    for note in storage.notes:
        lines.append(f"  Note:                {note}")
    return lines


def _format_gpu_lines(gpu: GpuInfo) -> list[str]:
    lines = [
        "",
        "[GPU & Display Inspection]",
        f"  Status:              {gpu.status}",
        f"  Scope:               {gpu.scope}",
        f"  /dev/dxg Interface:  {gpu.dxg_interface_present}",
        f"  Sources:             {', '.join(gpu.sources) if gpu.sources else 'None'}",
    ]
    if gpu.physical_gpus:
        lines.append("  Physical GPUs:")
        for dev in gpu.physical_gpus:
            vram = f"{dev.vram_total_mb} MiB" if dev.vram_total_mb is not None else "Unavailable"
            lines.append(
                f"    - {dev.name} (vendor={dev.vendor or 'Unknown'}, "
                f"driver={dev.driver or 'Unknown'}, vram={vram}, source={dev.source})"
            )
    else:
        lines.append("  Physical GPUs:       None directly accessible")

    if gpu.virtual_or_paravirtual_adapters:
        lines.append("  Virtual / Paravirtualized Display Adapters:")
        for dev in gpu.virtual_or_paravirtual_adapters:
            lines.append(
                f"    - {dev.name} (vendor={dev.vendor or 'Unknown'}, kind={dev.adapter_kind}, "
                f"driver={dev.driver or 'Unknown'}, pci={dev.pci_ids or 'N/A'})"
            )

    if gpu.unavailable_reason:
        lines.append(f"  Unavailable Reason:  {gpu.unavailable_reason}")
    for note in gpu.notes:
        lines.append(f"  Note:                {note}")
    return lines


def _format_motherboard_lines(board: MotherboardInfo) -> list[str]:
    lines = [
        "",
        "[Motherboard Inspection]",
        f"  Status:              {board.status}",
        f"  Scope:               {board.scope}",
        f"  Sources:             {', '.join(board.sources) if board.sources else 'None'}",
        f"  Manufacturer:        {board.manufacturer or 'Unavailable'}",
        f"  Model:               {board.model or 'Unavailable'}",
        f"  Version:             {board.version or 'Unavailable'}",
        f"  System Vendor:       {board.system_vendor or 'Unavailable'}",
        f"  System Product:      {board.system_product or 'Unavailable'}",
    ]
    if board.unavailable_reason:
        lines.append(f"  Unavailable Reason:  {board.unavailable_reason}")
    for note in board.notes:
        lines.append(f"  Note:                {note}")
    return lines


def _format_bios_lines(bios: BiosInfo) -> list[str]:
    lines = [
        "",
        "[BIOS / Firmware Inspection]",
        f"  Status:              {bios.status}",
        f"  Scope:               {bios.scope}",
        f"  Sources:             {', '.join(bios.sources) if bios.sources else 'None'}",
        f"  Vendor:              {bios.vendor or 'Unavailable'}",
        f"  Version:             {bios.version or 'Unavailable'}",
        f"  Release Date:        {bios.release_date or 'Unavailable'}",
    ]
    if bios.unavailable_reason:
        lines.append(f"  Unavailable Reason:  {bios.unavailable_reason}")
    for note in bios.notes:
        lines.append(f"  Note:                {note}")
    return lines


def format_snapshot_text(snapshot: HardwareSnapshot, section: str = "all") -> str:
    """Format a HardwareSnapshot as a human-readable report."""
    lines: list[str] = [
        "HardwareGPT - Phase 1 Linux Hardware Inspection (Phase 2 Extended)",
        "=" * 64,
        f"Collected (UTC): {snapshot.collected_at_utc.isoformat()}",
    ]

    if section in ("all", "env"):
        lines.extend(_format_env_lines(snapshot.environment))
    if section in ("all", "cpu"):
        lines.extend(_format_cpu_lines(snapshot.cpu))
    if section in ("all", "memory"):
        lines.extend(_format_memory_lines(snapshot.memory, snapshot.memory_hardware))
    if section in ("all", "storage"):
        lines.extend(_format_storage_lines(snapshot.storage))
    if section in ("all", "gpu"):
        lines.extend(_format_gpu_lines(snapshot.gpu))
    if section in ("all", "motherboard"):
        lines.extend(_format_motherboard_lines(snapshot.motherboard))
    if section in ("all", "bios"):
        lines.extend(_format_bios_lines(snapshot.bios))

    if section == "all" and snapshot.limitations:
        lines.append("")
        lines.append("[Phase 1 Limitations]")
        for item in snapshot.limitations:
            lines.append(f"  - {item}")

    return "\n".join(lines)


def _dispatch_model(
    dispatcher: ToolDispatcher,
    tool_id: str,
    model_cls: type,
):
    resp = dispatcher.dispatch(tool_id, {})
    if not resp.ok or resp.data is None:
        code = resp.error.code if resp.error else "DispatchError"
        msg = resp.error.message if resp.error else "Tool execution failed."
        raise RuntimeError(f"{code}: {msg}")
    return model_cls.model_validate(resp.data)


def _format_section_only(section: str, dispatcher: ToolDispatcher) -> str:
    """Execute only the approved tools required for a single CLI text section."""
    env = _dispatch_model(dispatcher, "get_environment_info", EnvironmentInfo)

    lines: list[str] = [
        "HardwareGPT - Phase 1 Linux Hardware Inspection (Phase 2 Extended)",
        "=" * 64,
        f"Collected (UTC): {datetime.now(timezone.utc).isoformat()}",
    ]

    if section == "env":
        lines.extend(_format_env_lines(env))
    elif section == "cpu":
        lines.extend(_format_cpu_lines(_dispatch_model(dispatcher, "get_cpu_info", CpuInfo)))
    elif section == "memory":
        mem = _dispatch_model(dispatcher, "get_memory_info", MemoryInfo)
        adv = _dispatch_model(dispatcher, "get_memory_hardware_info", AdvancedMemoryInfo)
        lines.extend(_format_memory_lines(mem, adv))
    elif section == "storage":
        lines.extend(_format_storage_lines(_dispatch_model(dispatcher, "get_storage_info", StorageInfo)))
    elif section == "gpu":
        lines.extend(_format_gpu_lines(_dispatch_model(dispatcher, "get_gpu_info", GpuInfo)))
    elif section == "motherboard":
        lines.extend(
            _format_motherboard_lines(
                _dispatch_model(dispatcher, "get_motherboard_info", MotherboardInfo)
            )
        )
    elif section == "bios":
        lines.extend(
            _format_bios_lines(_dispatch_model(dispatcher, "get_bios_info", BiosInfo))
        )

    if env.is_wsl and section != "env":
        lines.append("")
        lines.append("[WSL2 Boundary Note]")
        lines.append(f"  - {PHASE2_WSL2_LIMITATIONS[0]}")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="hardwaregpt",
        description="HardwareGPT: Read-only Linux hardware inspector (Phase 1 & Phase 2).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured Pydantic JSON output instead of human-readable text.",
    )
    parser.add_argument(
        "--section",
        choices=("all", "env", "cpu", "memory", "storage", "gpu", "motherboard", "bios"),
        default="all",
        help="Select which inspection section to display (text mode).",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List registered Phase 3 hardware tools, permissions, timeouts, and availability.",
    )
    parser.add_argument(
        "--view",
        choices=("standard", "summary", "evidence", "capabilities", "ai-envelope"),
        default="standard",
        help="Select output view mode (default: standard).",
    )
    parser.add_argument(
        "--llm-status",
        action="store_true",
        help="Check local Ollama server connectivity and version.",
    )
    parser.add_argument(
        "--llm-models",
        action="store_true",
        help="List locally installed Ollama models.",
    )
    parser.add_argument(
        "--llm-info",
        action="store_true",
        help="Display metadata, license, and capabilities for the selected Ollama model.",
    )
    parser.add_argument(
        "--llm-test",
        action="store_true",
        help="Run a single short local Ollama inference test using the trusted system prompt.",
    )
    parser.add_argument(
        "--llm-benchmark",
        action="store_true",
        help="Run the sequential local LLM benchmark and tool-calling compatibility probe.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Select approved local Ollama model tag for --chat, --ask, or --llm-* commands (default: qwen2.5:3b).",
    )
    parser.add_argument(
        "--ask",
        default=None,
        help="Ask a natural-language hardware question grounded in approved Linux inspection tools.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start interactive session-only multi-turn hardware assistant chat.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the local HardwareGPT Streamlit web interface on http://127.0.0.1:8501.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable Phase 9 deterministic hybrid routing for --ask or --chat.",
    )
    return parser


def _collect_selective_for_normalized(
    section: str,
    dispatcher: ToolDispatcher,
) -> tuple[HardwareSnapshot, tuple[str, ...]]:
    now_utc = datetime.now(timezone.utc)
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

    kwargs: dict[str, object] = {
        "collected_at_utc": now_utc,
        "environment": placeholder_env,
        "cpu": placeholder_cpu,
        "memory": placeholder_mem,
        "storage": placeholder_storage,
    }
    if section == "env":
        kwargs["environment"] = _dispatch_model(dispatcher, "get_environment_info", EnvironmentInfo)
        return HardwareSnapshot(**kwargs), ("environment",)
    if section == "cpu":
        kwargs["cpu"] = _dispatch_model(dispatcher, "get_cpu_info", CpuInfo)
        return HardwareSnapshot(**kwargs), ("cpu",)
    if section == "memory":
        kwargs["memory"] = _dispatch_model(dispatcher, "get_memory_info", MemoryInfo)
        kwargs["memory_hardware"] = _dispatch_model(
            dispatcher, "get_memory_hardware_info", AdvancedMemoryInfo
        )
        return HardwareSnapshot(**kwargs), ("memory", "memory_hardware")
    if section == "storage":
        kwargs["storage"] = _dispatch_model(dispatcher, "get_storage_info", StorageInfo)
        return HardwareSnapshot(**kwargs), ("storage",)
    if section == "gpu":
        kwargs["gpu"] = _dispatch_model(dispatcher, "get_gpu_info", GpuInfo)
        return HardwareSnapshot(**kwargs), ("gpu",)
    if section == "motherboard":
        kwargs["motherboard"] = _dispatch_model(dispatcher, "get_motherboard_info", MotherboardInfo)
        return HardwareSnapshot(**kwargs), ("motherboard",)
    if section == "bios":
        kwargs["bios"] = _dispatch_model(dispatcher, "get_bios_info", BiosInfo)
        return HardwareSnapshot(**kwargs), ("bios",)
    snapshot = _dispatch_model(dispatcher, "get_hardware_snapshot", HardwareSnapshot)
    return snapshot, (
        "environment",
        "cpu",
        "memory",
        "memory_hardware",
        "storage",
        "gpu",
        "motherboard",
        "bios",
    )


def _run_llm_cli_command(args: argparse.Namespace) -> int:
    try:
        cfg = LLMConfig(model=args.model) if args.model is not None else LLMConfig()
    except ValueError as exc:
        print(f"Invalid LLM configuration: {exc}", file=sys.stderr)
        return 2

    client = OllamaClient(config=cfg)

    if args.llm_status:
        healthy, version, err = client.check_health()
        if args.json:
            print(
                json.dumps(
                    {
                        "healthy": healthy,
                        "endpoint": cfg.endpoint,
                        "version": version,
                        "error": err,
                    },
                    indent=2,
                )
            )
        elif healthy:
            print(f"Ollama Status: ONLINE (endpoint={cfg.endpoint}, version={version})")
        else:
            print(f"Ollama Status: OFFLINE ({err})")
        return 0 if healthy else 1

    if args.llm_models:
        try:
            models = client.list_models()
        except OllamaClientError as exc:
            if args.json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            else:
                print(f"Ollama Error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps([m.model_dump(mode="json") for m in models], indent=2))
        else:
            print(f"Local Ollama Models ({len(models)} installed)")
            print("=" * 56)
            for m in models:
                size_disp = _fmt_gib(m.size_bytes) if m.size_bytes is not None else "Unknown"
                print(
                    f"  - {m.name} (params={m.parameter_size or 'N/A'}, "
                    f"quant={m.quantization_level or 'N/A'}, size={size_disp})"
                )
        return 0

    if args.llm_info:
        try:
            info = client.get_model_info(cfg.model)
        except OllamaClientError as exc:
            if args.json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            else:
                print(f"Ollama Error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(info.model_dump_json(indent=2))
        else:
            print(f"Ollama Model Info: {info.name}")
            print("=" * 56)
            print(f"  Family:        {info.family or 'Unknown'}")
            print(f"  Parameters:    {info.parameter_size or 'Unknown'}")
            print(f"  Quantization:  {info.quantization_level or 'Unknown'}")
            print(f"  Context Limit: {info.context_length or 'Unknown'}")
            print(f"  Capabilities:  {', '.join(info.capabilities) if info.capabilities else 'None'}")
            print(f"  License:       {info.license or 'Unknown'}")
        return 0

    if args.llm_test:
        resp = client.generate(
            "Respond in one concise sentence confirming you are ready as a read-only Linux hardware assistant.",
            system=HARDWAREGPT_SYSTEM_PROMPT,
            keep_alive=0,
        )
        if args.json:
            print(resp.model_dump_json(indent=2))
        elif resp.ok:
            tps = resp.metrics.tokens_per_second if resp.metrics else None
            wall = resp.metrics.total_wall_ms if resp.metrics else None
            print(f"Model: {resp.model} (wall={wall} ms, tok/s={tps})")
            print(f"Response: {resp.content}")
        else:
            print(
                f"Ollama Inference Error: {resp.error.code if resp.error else 'Error'}: "
                f"{resp.error.message if resp.error else 'Unknown failure'}",
                file=sys.stderr,
            )
        return 0 if resp.ok else 1

    if args.llm_benchmark:
        healthy, _ver, err = client.check_health()
        if not healthy:
            if args.json:
                print(json.dumps({"ok": False, "error": err}, indent=2))
            else:
                print(f"Ollama Error: {err}", file=sys.stderr)
            return 1
        report = run_benchmark_suite(client)
        if args.json:
            print(report.model_dump_json(indent=2))
        else:
            print(f"HardwareGPT Ollama Benchmark ({report.model})")
            print("=" * 64)
            print(
                f"  Context={report.num_ctx}, Predict={report.num_predict}, Temp={report.temperature}"
            )
            print(
                f"  Mem Avail (before -> after): {report.mem_available_mb_before} MiB -> "
                f"{report.mem_available_mb_after} MiB"
            )
            print(
                f"  Swap Used (before -> after): {report.swap_used_mb_before} MiB -> "
                f"{report.swap_used_mb_after} MiB"
            )
            print(
                f"  Avg tok/s={report.avg_tokens_per_second}, Avg TTFT={report.avg_ttft_ms} ms, "
                f"JSON pass={report.json_success_rate}%"
            )
            for c in report.cases:
                print(
                    f"  - [{ 'PASS' if c.ok else 'FAIL' }] {c.case_id}: "
                    f"wall={c.wall_ms}ms, ttft={c.ttft_ms}ms, tok/s={c.tokens_per_second}, "
                    f"eval={c.eval_count}, prompt={c.prompt_eval_count}"
                )
            if report.tool_probe_cases:
                print("  Tool-Calling Compatibility Probe (Non-Executing):")
                for p in report.tool_probe_cases:
                    names = [t.name for t in p.proposed_tools]
                    print(
                        f"    - [{ 'PASS' if p.passed_expectation else 'FAIL' }] {p.probe_id}: "
                        f"proposed={names}"
                    )
        return 0

    return 1


def _run_ask_cli_command(args: argparse.Namespace, policy: PrivilegePolicy) -> int:
    try:
        llm_cfg = LLMConfig(model=args.model) if args.model is not None else LLMConfig()
        orch_cfg = OrchestrationConfig(
            enable_hybrid_routing=bool(getattr(args, "hybrid", False)),
            enable_structured_presentation=bool(getattr(args, "hybrid", False)),
        )
    except ValueError as exc:
        print(f"Invalid AI configuration: {exc}", file=sys.stderr)
        return 2

    client = OllamaClient(config=llm_cfg)
    dispatcher = ToolDispatcher(privilege_policy=policy)
    orchestrator = HardwareAssistantOrchestrator(
        client=client,
        dispatcher=dispatcher,
        config=orch_cfg,
    )
    envelope = orchestrator.ask(args.ask)

    if args.json:
        print(envelope.model_dump_json(indent=2))
    else:
        print(f"HardwareGPT Answer [{envelope.answer_status.upper()}]")
        print("=" * 64)
        print(envelope.answer_text)
        if envelope.verified_facts:
            fact_ids = ", ".join(f.fact_id for f in envelope.verified_facts[:8])
            more = f" (+{len(envelope.verified_facts) - 8} more)" if len(envelope.verified_facts) > 8 else ""
            print(f"\nVerified Evidence ({len(envelope.verified_facts)} facts): {fact_ids}{more}")
        if envelope.hardware_scopes:
            print(f"Hardware Scope(s): {', '.join(envelope.hardware_scopes)}")
        if envelope.tool_executions:
            tools_str = ", ".join(f"{t.tool_id}[{t.status}]" for t in envelope.tool_executions)
            print(f"Tools Executed: {tools_str}")
        if envelope.warnings:
            print("Warnings:")
            for w in envelope.warnings:
                print(f"  - {w}")

    return 1 if envelope.answer_status == "error" else 0


def _print_chat_help() -> None:
    print("Supported local chat commands:")
    print("  /help     Display supported local commands.")
    print("  /reset    Clear current session conversation memory.")
    print("  /context  Display sanitized topic and session-state metadata.")
    print("  /exit     End the interactive session.")


def _run_chat_loop(manager: ConversationManager, *, model_name: str) -> int:
    session_id = manager.start_session()
    print("HardwareGPT Interactive Chat")
    print(f"Local model: {model_name}")
    print("Hardware inspection mode: read-only")
    print("Conversation memory: session-only")
    print("Type /help for local commands or /exit to quit.\n")

    try:
        while True:
            try:
                raw_line = input("You: ")
            except EOFError:
                print("\nSession ended (EOF). Conversation memory cleared.")
                return 0
            except KeyboardInterrupt:
                print("\nSession interrupted (Ctrl+C). Conversation memory cleared.")
                return 0

            stripped = raw_line.strip()
            if not stripped:
                continue

            if stripped.startswith("/"):
                cmd = stripped.split()[0].lower()
                if cmd == "/help":
                    _print_chat_help()
                elif cmd == "/reset":
                    manager.reset_session(session_id)
                    print("Conversation session memory cleared.")
                elif cmd == "/context":
                    ctx = manager.get_context_view(session_id)
                    print("Sanitized Session Context:")
                    print(f"  Turns committed:   {ctx.turn_count} (retained={ctx.retained_turns})")
                    print(f"  Active topic:      {ctx.active_topic or 'none'}")
                    print(f"  Recent topics:     {', '.join(ctx.recent_topics) if ctx.recent_topics else 'none'}")
                    print(f"  Last status:       {ctx.last_answer_status or 'none'}")
                    if ctx.pending_clarification_candidates:
                        print(f"  Clarification:     {', '.join(ctx.pending_clarification_candidates)}")
                    if ctx.retained_historical_summary:
                        print("  Historical state:")
                        for item in ctx.retained_historical_summary:
                            print(f"    - {item}")
                    print(f"  Serialized bytes:  {ctx.session_serialized_bytes}")
                elif cmd in ("/exit", "/quit"):
                    print("Goodbye. Session memory cleared.")
                    return 0
                else:
                    print(f"Unknown local command {cmd!r}. Type /help for supported commands.")
                continue

            turn_resp = manager.handle_turn(session_id, stripped)
            tag = " [HISTORICAL]" if turn_resp.is_historical_response else ""
            print(f"HardwareGPT{tag}: {turn_resp.answer_text}")
            if turn_resp.warnings:
                for w in turn_resp.warnings[:3]:
                    print(f"  [Note] {w}")
            print()
    finally:
        manager.end_session(session_id)


def _run_chat_cli_command(args: argparse.Namespace, policy: PrivilegePolicy) -> int:
    try:
        llm_cfg = LLMConfig(model=args.model) if args.model is not None else LLMConfig()
        orch_cfg = OrchestrationConfig(
            enable_hybrid_routing=bool(getattr(args, "hybrid", False)),
            enable_structured_presentation=bool(getattr(args, "hybrid", False)),
        )
        conv_cfg = ConversationConfig()
    except ValueError as exc:
        print(f"Invalid AI configuration: {exc}", file=sys.stderr)
        return 2

    client = OllamaClient(config=llm_cfg)
    dispatcher = ToolDispatcher(privilege_policy=policy)
    orchestrator = HardwareAssistantOrchestrator(
        client=client,
        dispatcher=dispatcher,
        config=orch_cfg,
    )
    manager = ConversationManager(
        orchestrator=orchestrator,
        config=conv_cfg,
        orchestration_config=orch_cfg,
    )
    return _run_chat_loop(manager, model_name=llm_cfg.model)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    llm_flags = (
        args.llm_status,
        args.llm_models,
        args.llm_info,
        args.llm_test,
        args.llm_benchmark,
    )
    llm_count = sum(1 for flag in llm_flags if flag)
    ask_active = args.ask is not None
    chat_active = bool(args.chat)
    ui_active = bool(args.ui)

    if ui_active and (chat_active or ask_active or llm_count > 0):
        parser.error("--ui cannot be combined with --chat, --ask, or --llm-* commands.")
    if ui_active and (args.json or args.list_tools or args.view != "standard" or args.section != "all" or args.model is not None or args.hybrid):
        parser.error("--ui cannot be combined with --json, --list-tools, --view, --section, --model, or --hybrid.")
    if args.hybrid and not (ask_active or chat_active):
        parser.error("--hybrid can only be used with --ask or --chat.")

    if chat_active and (ask_active or llm_count > 0):
        parser.error("--chat cannot be combined with --ask or --llm-* commands.")
    if chat_active and (args.json or args.list_tools or args.view != "standard" or args.section != "all"):
        parser.error("--chat cannot be combined with --json, --list-tools, --view, or --section.")
    if ask_active and llm_count > 0:
        parser.error("--ask cannot be combined with --llm-* commands.")
    if ask_active and (args.list_tools or args.view != "standard" or args.section != "all"):
        parser.error("--ask cannot be combined with --list-tools, --view, or --section.")
    if llm_count > 1:
        parser.error("Only one --llm-* command may be specified at a time.")
    if llm_count == 1 and (
        args.list_tools or args.view != "standard" or args.section != "all"
    ):
        parser.error("--llm-* commands cannot be combined with --list-tools, --view, or --section.")
    if llm_count == 0 and not ask_active and not chat_active and args.model is not None:
        parser.error("--model can only be used with --chat, --ask, or --llm-* commands.")

    if args.list_tools and (args.view != "standard" or args.section != "all"):
        parser.error("--list-tools cannot be combined with --view or --section.")

    policy = PrivilegePolicy()
    try:
        policy.ensure_unprivileged_process()
    except PrivilegeViolationError as exc:
        print(f"Security policy violation: {exc}", file=sys.stderr)
        return 1

    if ui_active:
        from hardwaregpt.ui.launcher import launch_ui

        return launch_ui()

    if chat_active:
        return _run_chat_cli_command(args, policy)

    if ask_active:
        return _run_ask_cli_command(args, policy)

    if llm_count == 1:
        return _run_llm_cli_command(args)

    if args.list_tools:
        catalog = get_tool_catalog(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )
        if args.json:
            print(json.dumps([item.model_dump(mode="json") for item in catalog], indent=2))
        else:
            print("HardwareGPT - Registered Tools (Phase 3)")
            print("=" * 64)
            for item in catalog:
                print(
                    f"  - {item.tool_id} [{item.availability}] "
                    f"perm={item.required_permission} timeout={item.timeout_seconds:.1f}s"
                )
                print(f"    {item.description}")
        return 0

    dispatcher = ToolDispatcher(privilege_policy=policy)

    if args.view == "standard":
        if args.json or args.section == "all":
            snapshot = _dispatch_model(dispatcher, "get_hardware_snapshot", HardwareSnapshot)
            if args.json:
                print(snapshot.model_dump_json(indent=2))
            else:
                print(format_snapshot_text(snapshot, section="all"))
        else:
            print(_format_section_only(args.section, dispatcher))
        return 0

    if args.view == "ai-envelope":
        section_tool_map = {
            "all": "get_hardware_snapshot",
            "env": "get_environment_info",
            "cpu": "get_cpu_info",
            "memory": "get_memory_info",
            "storage": "get_storage_info",
            "gpu": "get_gpu_info",
            "motherboard": "get_motherboard_info",
            "bios": "get_bios_info",
        }
        envelope = dispatcher.dispatch_normalized(section_tool_map[args.section], {})
        print(envelope.model_dump_json())
        return 0

    snapshot, inspected_components = _collect_selective_for_normalized(args.section, dispatcher)
    report, evidence = normalize_hardware_snapshot(
        snapshot,
        inspected_components=inspected_components,
    )
    capabilities = assess_capabilities(report, evidence)

    if args.view == "summary":
        summary_text = generate_deterministic_summary(report, capabilities)
        if args.json:
            print(
                json.dumps(
                    {
                        "summary": summary_text,
                        "capabilities": capabilities.model_dump(mode="json"),
                        "limitations": list(report.limitations),
                    },
                    indent=2,
                )
            )
        else:
            print(summary_text)
    elif args.view == "evidence":
        if args.json:
            print(
                json.dumps(
                    {
                        "normalized_data": report.model_dump(mode="json"),
                        "evidence": [f.model_dump(mode="json") for f in evidence],
                    },
                    indent=2,
                )
            )
        else:
            print("HardwareGPT Evidence & Provenance")
            print("=" * 56)
            for fact in evidence:
                deps = f" <- [{', '.join(fact.derived_from)}]" if fact.derived_from else ""
                unit_str = f" {fact.unit}" if fact.unit else ""
                print(
                    f"  - {fact.fact_id}: {fact.value}{unit_str} "
                    f"[{fact.fact_kind}, status={fact.availability_status}, scope={fact.scope}, src={fact.source}]{deps}"
                )
    elif args.view == "capabilities":
        if args.json:
            print(capabilities.model_dump_json(indent=2))
        else:
            print("HardwareGPT Capability Assessment")
            print("=" * 56)
            for cap in capabilities.capabilities:
                reason = f" ({cap.unavailable_reason})" if cap.unavailable_reason else ""
                print(
                    f"  - {cap.label:<34} {cap.availability_status:<14} "
                    f"scope={cap.scope}{reason}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
