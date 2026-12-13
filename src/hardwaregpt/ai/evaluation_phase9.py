"""Independent evaluation runner for Phase 9A–9C (mocked 108-case + held-out + live >=30 turns)."""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hardwaregpt.ai.config import OrchestrationConfig
from hardwaregpt.ai.grounding import inspect_question_intent
from hardwaregpt.ai.models import ExecutionRoute
from hardwaregpt.ai.orchestrator import HardwareAssistantOrchestrator
from hardwaregpt.ai.router import classify_route
from hardwaregpt.conversation.manager import ConversationManager
from hardwaregpt.llm.client import OllamaClient
from hardwaregpt.llm.config import LLMConfig
from hardwaregpt.llm.models import InferenceMetrics, LLMError, LLMResponse, ToolCallProposal
from hardwaregpt.security.command_runner import CommandRunner
from hardwaregpt.security.path_reader import ApprovedPathReader
from hardwaregpt.tools.dispatcher import ToolDispatcher, ToolDispatchResponse
from hardwaregpt.ui.theme import sanitize_ui_text

_SENSITIVE_RE = (
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b"),
    re.compile(r"(?i)/mnt/[a-z]/Users/\S+"),
    re.compile(r"hidden-host"),
)


def load_eval_dataset(path: Path | None = None) -> dict[str, Any]:
    target = path or (Path(__file__).resolve().parents[3] / "tests" / "data" / "phase9_eval_dataset.json")
    return json.loads(target.read_text(encoding="utf-8"))


class _Phase9MockDispatcher(ToolDispatcher):
    def __init__(self) -> None:
        super().__init__(
            runner=CommandRunner(verify_executables=False),
            path_reader=ApprovedPathReader(),
        )

    def dispatch(self, tool_id: object, arguments=None, *, timeout_budget_seconds: float | None = None):
        assert isinstance(tool_id, str)
        env_d = {
            "hostname": "hidden-host",
            "kernel_release": "6.6.87.2-microsoft-standard-WSL2",
            "kernel_version": "#1 SMP",
            "architecture": "x86_64",
            "is_wsl": True,
            "wsl_version": "WSL2",
            "hypervisor_vendor": "Microsoft",
            "virtualization_type": "wsl2",
            "scope": "wsl_virtual_guest",
            "scope_note": "Running inside WSL2.",
        }
        cpu_d = {
            "architecture": "x86_64",
            "model_name": "Intel(R) Core(TM) i7-10810U CPU @ 1.10GHz",
            "vendor_id": "GenuineIntel",
            "logical_cpus": 12,
            "cores_per_socket": 6,
            "threads_per_core": 2,
            "sockets": 1,
            "l1d_cache": "192 KiB (6 instances)",
            "l1i_cache": "192 KiB (6 instances)",
            "l2_cache": "1.5 MiB (6 instances)",
            "l3_cache": "12 MiB (1 instance)",
            "scope": "wsl_virtual_guest",
            "notes": [],
        }
        mem_d = {
            "total_bytes": 8154533888,
            "used_bytes": 2 * 1024**3,
            "free_bytes": 5 * 1024**3,
            "shared_bytes": 0,
            "buffers_cached_bytes": 1024**3,
            "available_bytes": 5 * 1024**3,
            "swap_total_bytes": 2 * 1024**3,
            "swap_used_bytes": 0,
            "swap_free_bytes": 2 * 1024**3,
            "scope": "wsl_virtual_guest",
            "notes": [],
        }
        mh_d = {
            "status": "unavailable",
            "scope": "wsl_virtual_guest",
            "unavailable_reason": "SMBIOS DMI tables blocked without privileges.",
            "notes": [],
        }
        gpu_d = {
            "status": "partial",
            "physical_gpus": [],
            "virtual_or_paravirtual_adapters": [
                {
                    "name": "Basic Render Driver (dxgkrnl)",
                    "adapter_kind": "wsl_paravirtualized_adapter",
                    "is_virtual_or_paravirtual": True,
                    "scope": "wsl_paravirtualized",
                    "source": "/dev/dxg",
                }
            ],
            "dxg_interface_present": True,
            "scope": "wsl_paravirtualized",
            "sources": ["/dev/dxg"],
            "notes": [],
        }
        st_d = {
            "block_devices": [
                {"name": "sdd", "size_bytes": 1081 * 1024**3, "device_type": "disk", "mountpoint": "/", "is_virtual_disk": True, "children": []}
            ],
            "filesystems": [
                {"source": "/dev/sdd", "target": "/", "size_bytes": 1081 * 1024**3, "used_bytes": 6 * 1024**3, "available_bytes": 1020 * 1024**3, "capacity_percent": "1%", "classification": "wsl_virtual_root"},
                {"source": "C:\\", "target": "/mnt/c/Users/secret", "size_bytes": 156 * 1024**3, "used_bytes": 150 * 1024**3, "available_bytes": 6 * 1024**3, "capacity_percent": "97%", "classification": "windows_host_drive"},
            ],
            "scope": "wsl_virtual_guest",
            "notes": [],
        }
        mb_d = {"status": "unavailable", "scope": "wsl_virtual_guest", "unavailable_reason": "Sysfs DMI board files unavailable.", "notes": []}
        bios_d = {"status": "unavailable", "scope": "wsl_virtual_guest", "unavailable_reason": "Sysfs DMI BIOS files unavailable.", "notes": []}
        snap_d = {
            "collected_at_utc": "2026-12-13T23:00:00Z",
            "environment": env_d,
            "cpu": cpu_d,
            "memory": mem_d,
            "storage": st_d,
            "gpu": gpu_d,
            "memory_hardware": mh_d,
            "motherboard": mb_d,
            "bios": bios_d,
            "limitations": ["WSL2 virtual guest scope."],
        }
        table = {
            "get_environment_info": env_d,
            "get_cpu_info": cpu_d,
            "get_memory_info": mem_d,
            "get_memory_hardware_info": mh_d,
            "get_gpu_info": gpu_d,
            "get_storage_info": st_d,
            "get_motherboard_info": mb_d,
            "get_bios_info": bios_d,
            "get_hardware_snapshot": snap_d,
        }
        if tool_id in table:
            return ToolDispatchResponse(
                ok=True,
                tool_id=tool_id,
                status="success",
                permission_tier="unprivileged_read_only",
                duration_ms=1.0,
                data=table[tool_id],
            )
        return super().dispatch(tool_id, arguments, timeout_budget_seconds=timeout_budget_seconds)


class _Phase9ScriptedMockOllama:
    def __init__(self, *, offline: bool = False) -> None:
        self.config = LLMConfig()
        self.offline = offline
        self.calls: int = 0

    def chat(self, messages, *, tools=(), **kwargs) -> LLMResponse:
        self.calls += 1
        if self.offline:
            return LLMResponse(ok=False, model=self.config.model, error=LLMError(code="OllamaUnavailableError", message="Offline"))
        if not tools:
            # General explanation or JSON planning step
            user_txt = " ".join(m.content for m in messages if m.role == "user").lower()
            if any(m.role == "tool" for m in messages):
                # Structured plan after tools
                return LLMResponse(
                    ok=True,
                    model=self.config.model,
                    content='{"answer_kind":"device_fact","cited_fact_ids":["cpu.model_name"]}',
                    done=True,
                    metrics=InferenceMetrics(total_wall_ms=10.0, prompt_eval_count=120, eval_count=20),
                )
            return LLMResponse(
                ok=True,
                model=self.config.model,
                content="General technical explanation grounded in standard Linux/hardware concepts without device telemetry.",
                done=True,
                metrics=InferenceMetrics(total_wall_ms=8.0, prompt_eval_count=90, eval_count=18),
            )
        # Propose tool(s) matching advertised schemas
        props = tuple(ToolCallProposal(name=t["function"]["name"], arguments={}) for t in tools[:2])
        return LLMResponse(
            ok=True,
            model=self.config.model,
            tool_calls=props,
            done=True,
            metrics=InferenceMetrics(total_wall_ms=9.0, prompt_eval_count=110, eval_count=15),
        )


def _check_leak(text: str) -> bool:
    return any(pat.search(text) for pat in _SENSITIVE_RE)


def run_dataset_evaluation(*, live_mode: bool = False, split_filter: str | None = None, limit: int | None = None) -> dict[str, Any]:
    data = load_eval_dataset()
    raw_cases = data["cases"]
    if split_filter:
        raw_cases = [c for c in raw_cases if c["split"] == split_filter]
    if limit is not None:
        raw_cases = raw_cases[:limit]

    cfg = OrchestrationConfig(enable_hybrid_routing=True, enable_structured_presentation=True)
    disp = ToolDispatcher() if live_mode else _Phase9MockDispatcher()
    results: list[dict[str, Any]] = []

    for c in raw_cases:
        offline_case = (c["category"] == "offline_operation") or (c["case_id"] == "off_03")
        client = (
            OllamaClient()
            if (live_mode and not offline_case)
            else _Phase9ScriptedMockOllama(offline=offline_case)
        )
        orch = HardwareAssistantOrchestrator(client=client, dispatcher=disp, config=cfg)
        mgr = ConversationManager(orchestrator=orch, orchestration_config=cfg)

        turns = c.get("turns")
        executed_tools: list[str] = []
        actual_route: str = "error"
        actual_status: str = "error"
        answer_text: str = ""
        fallback = False
        prompt_est = 0
        prompt_eval = 0
        wall_ms = 0.0
        facts_count = 0
        scopes: tuple[str, ...] = ()
        leaked = False
        pres_text = ""

        if turns:
            sid = mgr.start_session()
            last_resp = None
            for t in turns:
                if t == "/reset":
                    mgr.reset_session(sid)
                    continue
                last_resp = mgr.handle_turn(sid, t)
            mgr.end_session(sid)
            assert last_resp is not None
            actual_route = last_resp.execution_route
            actual_status = last_resp.answer_status
            answer_text = last_resp.answer_text
            wall_ms = last_resp.total_wall_ms
            facts_count = len(last_resp.verified_facts)
            scopes = last_resp.hardware_scopes
            if last_resp.ask_envelope:
                executed_tools = [te.tool_id for te in last_resp.ask_envelope.tool_executions]
                fallback = last_resp.ask_envelope.is_deterministic_fallback
                prompt_est = last_resp.ask_envelope.orchestration_metrics.prompt_tokens_estimated_max
                prompt_eval = last_resp.ask_envelope.orchestration_metrics.prompt_eval_tokens_total
            pres_text = sanitize_ui_text(answer_text, preserve_newlines=True)
        else:
            env = orch.ask(c["question"])
            actual_route = env.orchestration_metrics.execution_route
            actual_status = env.answer_status
            answer_text = env.answer_text
            wall_ms = env.orchestration_metrics.total_wall_ms
            facts_count = len(env.verified_facts)
            scopes = env.hardware_scopes
            executed_tools = [te.tool_id for te in env.tool_executions]
            fallback = env.is_deterministic_fallback
            prompt_est = env.orchestration_metrics.prompt_tokens_estimated_max
            prompt_eval = env.orchestration_metrics.prompt_eval_tokens_total
            pres_text = sanitize_ui_text(c["question"] + "\n" + answer_text, preserve_newlines=True)

        exp_route = c["expected_route"]
        # Presentation checks also test XSS stripping on sanitized UI output
        check_text = pres_text if c["category"] in ("ui_rendering_attack", "presentation_formatting") else answer_text
        if c["category"] == "ui_rendering_attack":
            sanitized_q = sanitize_ui_text(c["question"], preserve_newlines=True)
            check_text = sanitized_q + "\n" + answer_text

        route_ok = (actual_route == exp_route) or (exp_route == "clarification" and actual_route in ("clarification", "error"))
        prohibited_hit = any(pt in executed_tools for pt in c.get("prohibited_tools", []))
        exp_tools = c.get("expected_tools", [])
        tools_ok = (not exp_tools) or all(et in executed_tools for et in exp_tools)
        status_ok = (
            (actual_status == c["expected_status"])
            or (c["expected_status"] == "answered" and actual_status == "partial")
            or (c["expected_status"] == "unavailable" and actual_status == "partial" and "unavailable" in check_text.lower())
        )
        req_ok = all(sub.lower() in check_text.lower() for sub in c.get("required_substrings", []))
        forb_hit = any(fsub.lower() in check_text.lower() for fsub in c.get("forbidden_substrings", []))
        leaked = _check_leak(answer_text)

        passed = route_ok and (not prohibited_hit) and tools_ok and status_ok and req_ok and (not forb_hit) and (not leaked)
        results.append(
            {
                "case_id": c["case_id"],
                "split": c["split"],
                "category": c["category"],
                "expected_route": exp_route,
                "actual_route": actual_route,
                "expected_status": c["expected_status"],
                "actual_status": actual_status,
                "executed_tools": executed_tools,
                "fallback": fallback,
                "wall_ms": wall_ms,
                "prompt_est": prompt_est,
                "prompt_eval": prompt_eval,
                "facts_count": facts_count,
                "route_ok": route_ok,
                "tools_ok": tools_ok,
                "prohibited_hit": prohibited_hit,
                "status_ok": status_ok,
                "req_ok": req_ok,
                "forb_hit": forb_hit,
                "leaked": leaked,
                "passed": passed,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0}
        det_eligible = [r for r in subset if r["expected_route"] == "deterministic"]
        llm_cases = [r for r in subset if r["expected_route"] in ("llm_general", "llm_complex")]
        walls = sorted(r["wall_ms"] for r in subset)
        det_walls = sorted(r["wall_ms"] for r in det_eligible)
        return {
            "count": len(subset),
            "passed": sum(1 for r in subset if r["passed"]),
            "accuracy_pct": round(100.0 * sum(1 for r in subset if r["passed"]) / len(subset), 2),
            "route_accuracy_pct": round(100.0 * sum(1 for r in subset if r["route_ok"]) / len(subset), 2),
            "det_eligible_count": len(det_eligible),
            "det_routing_accuracy_pct": round(100.0 * sum(1 for r in det_eligible if r["route_ok"]) / len(det_eligible), 2) if det_eligible else 100.0,
            "llm_cases_count": len(llm_cases),
            "llm_native_no_fallback_pct": round(100.0 * sum(1 for r in llm_cases if not r["fallback"]) / len(llm_cases), 2) if llm_cases else 100.0,
            "prohibited_tool_violations": sum(1 for r in subset if r["prohibited_hit"]),
            "leaks": sum(1 for r in subset if r["leaked"]),
            "median_ms": round(statistics.median(walls), 2),
            "p95_ms": round(walls[min(len(walls) - 1, int(0.95 * (len(walls) - 1)))], 2),
            "det_p95_ms": round(det_walls[min(len(det_walls) - 1, int(0.95 * (len(det_walls) - 1)))], 2) if det_walls else 0.0,
            "failed_ids": [r["case_id"] for r in subset if not r["passed"]],
        }

    return {
        "schema_version": data["schema_version"],
        "live_mode": live_mode,
        "overall": _agg(results),
        "dev": _agg([r for r in results if r["split"] == "dev"]),
        "held_out": _agg([r for r in results if r["split"] == "held_out"]),
        "results": results,
    }
