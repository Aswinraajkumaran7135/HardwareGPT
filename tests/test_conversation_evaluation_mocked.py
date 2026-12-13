"""Automated assertion test wrapping the 16-scenario mocked multi-turn evaluation suite."""

from __future__ import annotations

from hardwaregpt.conversation.evaluation import run_multi_turn_evaluation


def test_mocked_multi_turn_evaluation_meets_all_phase7_targets() -> None:
    report = run_multi_turn_evaluation(live_mode=False)
    assert report.total_scenarios == 16
    assert report.total_evaluated_turns >= 48
    assert report.followup_resolution_accuracy_pct >= 90.0
    assert report.final_answer_accuracy_pct >= 90.0
    assert report.freshness_compliance_pct == 100.0
    assert report.session_isolation_violations_total == 0
    assert report.unauthorized_executions_total == 0
    assert report.unsupported_claims_total == 0
    assert report.privacy_violations_total == 0
    assert report.context_budget_violations_total == 0
    assert report.unnecessary_clarifications == 0
    assert report.failed_turns == ()
