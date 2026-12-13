"""Tests for AIReadyResponseEnvelope, UTF-8 size limits, dispatcher normalization, and CLI --view modes."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from hardwaregpt.cli import main as cli_main
from hardwaregpt.models import (
    CpuInfo,
    EnvironmentInfo,
    FilesystemMountInfo,
    HardwareSnapshot,
    MemoryInfo,
    StorageInfo,
)
from hardwaregpt.normalization.capabilities import assess_capabilities
from hardwaregpt.normalization.envelope import (
    AIReadyResponseEnvelope,
    MAX_AI_RESPONSE_BYTES,
    build_ai_ready_envelope,
)
from hardwaregpt.normalization.evidence import validate_evidence_graph
from hardwaregpt.normalization.normalizer import normalize_hardware_snapshot
from hardwaregpt.tools.dispatcher import ToolDispatcher


def test_ai_envelope_utf8_size_limit_and_evidence_integrity_after_compaction() -> None:
    ts = datetime(2026, 12, 13, 17, 0, 0, tzinfo=timezone.utc)
    # Use multi-byte Unicode in mountpoints + many filesystems to stress UTF-8 byte sizing.
    filesystems = [
        FilesystemMountInfo(
            source="tmpfs",
            target=f"/run/runtime_{i}_ümlaut",
            size_bytes=4096 * (i + 1),
            used_bytes=0,
            available_bytes=4096 * (i + 1),
            capacity_percent="0%",
            classification="virtual_or_wsl_runtime",
        )
        for i in range(25)
    ] + [
        FilesystemMountInfo(
            source=f"/dev/sdx{i}",
            target=f"/mnt/data_{i}_日本語",
            size_bytes=100 * (1024**3),
            used_bytes=20 * (1024**3),
            available_bytes=80 * (1024**3),
            capacity_percent="20%",
            classification="linux_filesystem",
        )
        for i in range(15)
    ]

    snap = HardwareSnapshot(
        collected_at_utc=ts,
        environment=EnvironmentInfo(
            hostname="ark",
            kernel_release="6.18-wsl2",
            kernel_version="Linux 6.18",
            architecture="x86_64",
            is_wsl=True,
            wsl_version="WSL2",
            scope="wsl_virtual_guest",
            scope_note="WSL2 guest VM",
        ),
        cpu=CpuInfo(
            architecture="x86_64",
            model_name="Test CPU",
            logical_cpus=8,
            scope="wsl_virtual_guest",
        ),
        memory=MemoryInfo(
            total_bytes=8 * (1024**3),
            used_bytes=1 * (1024**3),
            free_bytes=7 * (1024**3),
            shared_bytes=0,
            buffers_cached_bytes=0,
            available_bytes=7 * (1024**3),
            swap_total_bytes=0,
            swap_used_bytes=0,
            swap_free_bytes=0,
            scope="wsl_virtual_guest",
        ),
        storage=StorageInfo(
            filesystems=filesystems,
            scope="wsl_virtual_guest",
        ),
        limitations=["WSL2 VM boundary applies."],
    )

    report, evidence = normalize_hardware_snapshot(snap)
    caps = assess_capabilities(report, evidence)

    # Tight budget forcing structural compaction without JSON string slicing.
    tight_budget = 6500
    env = build_ai_ready_envelope(
        tool_id="get_hardware_snapshot",
        execution_status="success",
        observation_timestamp=ts,
        generated_at_utc=ts,
        report=report,
        evidence=evidence,
        capabilities=caps,
        max_response_bytes=tight_budget,
    )

    serialized = env.model_dump_json()
    assert len(serialized.encode("utf-8")) <= tight_budget
    reparsed = AIReadyResponseEnvelope.model_validate_json(serialized)
    validate_evidence_graph(reparsed.evidence)
    assert reparsed.warnings
    assert "WSL2 VM boundary applies." in reparsed.limitations

    # Extremely tight budget must return a small structured error envelope.
    tiny_budget = 900
    tiny_env = build_ai_ready_envelope(
        tool_id="get_hardware_snapshot",
        execution_status="success",
        observation_timestamp=ts,
        generated_at_utc=ts,
        report=report,
        evidence=evidence,
        capabilities=caps,
        max_response_bytes=tiny_budget,
    )
    assert len(tiny_env.model_dump_json().encode("utf-8")) <= tiny_budget
    assert tiny_env.execution_status == "error"
    assert tiny_env.sanitized_error is not None
    assert tiny_env.sanitized_error.code == "ResponseSizeExceeded"

    with pytest.raises(ValueError, match="max_response_bytes"):
        build_ai_ready_envelope(
            tool_id="get_hardware_snapshot",
            execution_status="success",
            observation_timestamp=ts,
            generated_at_utc=ts,
            max_response_bytes=100,
        )


def test_dispatcher_normalized_preserves_phase3_security_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatcher = ToolDispatcher()

    # Unknown tool rejected in dispatch_normalized_json
    bad_env = dispatcher.dispatch_normalized_json(
        json.dumps({"tool_id": "bash; id", "arguments": {}})
    )
    assert bad_env.execution_status == "rejected"
    assert bad_env.sanitized_error is not None
    assert bad_env.sanitized_error.code == "UnknownTool"
    assert bad_env.normalized_data is None

    # Live WSL2 snapshot via dispatch_normalized
    ok_env = dispatcher.dispatch_normalized("get_hardware_snapshot", {})
    assert ok_env.schema_version == "1.0.0"
    assert ok_env.execution_status == "success"
    assert len(ok_env.model_dump_json().encode("utf-8")) <= MAX_AI_RESPONSE_BYTES
    assert ok_env.capabilities is not None
    assert len(ok_env.capabilities.capabilities) == 10

    # Root execution blocked even through dispatch_normalized
    monkeypatch.setattr("os.geteuid", lambda: 0)
    root_env = dispatcher.dispatch_normalized("get_cpu_info", {})
    assert root_env.execution_status == "permission_denied"
    assert root_env.sanitized_error is not None
    assert root_env.sanitized_error.code == "PrivilegeViolation"


def test_cli_phase4_views_and_incompatible_flags(capsys) -> None:
    # --view summary (text & json)
    assert cli_main(["--view", "summary"]) == 0
    assert "HardwareGPT Deterministic Hardware Summary" in capsys.readouterr().out

    assert cli_main(["--view", "summary", "--json"]) == 0
    summary_json = json.loads(capsys.readouterr().out)
    assert "summary" in summary_json and "capabilities" in summary_json

    # --view evidence (text & json)
    assert cli_main(["--view", "evidence"]) == 0
    assert "HardwareGPT Evidence & Provenance" in capsys.readouterr().out

    assert cli_main(["--view", "evidence", "--json"]) == 0
    ev_json = json.loads(capsys.readouterr().out)
    assert "normalized_data" in ev_json and "evidence" in ev_json

    # --view capabilities selective section
    assert cli_main(["--section", "cpu", "--view", "capabilities", "--json"]) == 0
    caps_json = json.loads(capsys.readouterr().out)
    cap_map = {c["capability_id"]: c["availability_status"] for c in caps_json["capabilities"]}
    assert cap_map["cpu_inspection"] == "available"
    assert cap_map["bios_inspection"] == "not_inspected"

    # --view ai-envelope
    assert cli_main(["--view", "ai-envelope"]) == 0
    env_out = capsys.readouterr().out
    parsed_env = AIReadyResponseEnvelope.model_validate_json(env_out)
    assert parsed_env.schema_version == "1.0.0"
    assert len(env_out.encode("utf-8")) <= MAX_AI_RESPONSE_BYTES

    # Incompatible flag combinations exit non-zero cleanly via argparse
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--list-tools", "--view", "summary"])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info2:
        cli_main(["--list-tools", "--section", "cpu"])
    assert exc_info2.value.code == 2
