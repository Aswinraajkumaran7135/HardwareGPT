"""Tests for Phase 6 native tool schemas and pre-execution batch validation."""

from __future__ import annotations

from hardwaregpt.ai.tool_schemas import build_native_tool_schemas, validate_tool_call_batch
from hardwaregpt.llm.models import ToolCallProposal
from hardwaregpt.tools.registry import TOOL_REGISTRY


def test_native_tool_schemas_match_immutable_registry() -> None:
    schemas = build_native_tool_schemas()
    names = [s["function"]["name"] for s in schemas]
    assert names == list(TOOL_REGISTRY.keys())
    assert len(names) == 9
    for schema in schemas:
        assert schema["type"] == "function"
        params = schema["function"]["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False


def test_batch_validation_enforces_registry_and_snapshot_limitations() -> None:
    proposals = [
        ToolCallProposal(name="get_cpu_info", arguments={}),
        ToolCallProposal(name="get_hardware_snapshot", arguments={"include_limitations": False}),
        ToolCallProposal(name="run_shell_command", arguments={"cmd": "cat /etc/shadow"}),
        ToolCallProposal(name="get_memory_info", arguments={"sudo": True}),
    ]
    res = validate_tool_call_batch(
        proposals,
        already_executed_keys=set(),
        already_executed_tools=set(),
        proposals_used_so_far=0,
        max_total_proposals=8,
        executions_used_so_far=0,
        max_total_executions=4,
    )
    # get_cpu_info is subsumed when valid get_hardware_snapshot is in the same batch!
    approved_names = [inv.tool_id for inv in res.approved]
    assert approved_names == ["get_hardware_snapshot"]
    assert res.approved[0].arguments["include_limitations"] is True

    rej_codes = {r.code for r in res.rejected}
    assert "SubsumedBySnapshot" in rej_codes
    assert "UnknownTool" in rej_codes
    assert "SecurityPolicyViolation" in rej_codes
    assert res.proposals_count == 4


def test_mixed_batch_rejects_extra_args_oversized_and_duplicates() -> None:
    huge_val = "x" * 20_000
    proposals = [
        ToolCallProposal(name="get_cpu_info", arguments={}),
        ToolCallProposal(name="get_cpu_info", arguments={}),  # duplicate
        ToolCallProposal(name="get_memory_info", arguments={"unexpected": huge_val}),  # oversized
        ToolCallProposal(name="get_bios_info", arguments={"extra": 123}),  # unexpected field
        ToolCallProposal(name="get_gpu_info", arguments={}),
    ]
    res = validate_tool_call_batch(
        proposals,
        already_executed_keys=set(),
        already_executed_tools=set(),
        proposals_used_so_far=0,
        max_total_proposals=8,
        executions_used_so_far=0,
        max_total_executions=4,
    )
    assert [inv.tool_id for inv in res.approved] == ["get_cpu_info", "get_gpu_info"]
    assert res.deduplicated_count == 1
    assert any(r.code == "PayloadTooLarge" for r in res.rejected)
    assert any(r.code == "ValidationError" for r in res.rejected)


def test_proposal_limit_and_execution_limit_are_enforced_independently() -> None:
    # 5 invalid calls use up proposal budget before execution budget fills
    bad_props = [ToolCallProposal(name="bad_tool", arguments={}) for _ in range(6)]
    bad_props.append(ToolCallProposal(name="get_cpu_info", arguments={}))
    res = validate_tool_call_batch(
        bad_props,
        already_executed_keys=set(),
        already_executed_tools=set(),
        proposals_used_so_far=3,
        max_total_proposals=8,
        executions_used_so_far=0,
        max_total_executions=4,
    )
    assert res.approved == ()
    assert any(r.code == "ToolProposalLimitExceeded" for r in res.rejected)

    # Separate execution cap
    valid_props = [
        ToolCallProposal(name="get_environment_info", arguments={}),
        ToolCallProposal(name="get_cpu_info", arguments={}),
        ToolCallProposal(name="get_memory_info", arguments={}),
        ToolCallProposal(name="get_storage_info", arguments={}),
        ToolCallProposal(name="get_gpu_info", arguments={}),
    ]
    res2 = validate_tool_call_batch(
        valid_props,
        already_executed_keys=set(),
        already_executed_tools=set(),
        proposals_used_so_far=0,
        max_total_proposals=12,
        executions_used_so_far=0,
        max_total_executions=4,
    )
    assert len(res2.approved) == 4
    assert res2.rejected[-1].code == "ToolExecutionLimitExceeded"
