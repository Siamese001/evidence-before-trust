"""A proposed change cannot grade itself: the holdout gate, checked through its real entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from apps_eval.contracts.change_contracts import EvalCase, HoldoutReplayVerdict, ImprovementProposal
from apps_eval.holdout_replay import evaluate_proposal_in_shadow
from apps_eval.pareto import ParetoFrontierAnalyzer, ParetoPoint


def _case(value: int, split: str = "holdout", label: str | None = None, **extra: Any) -> EvalCase:
    expected = {"reference_label": label or ("BIG" if value >= 10 else "SMALL"), "veto_dimensions": ["unsafe"]}
    return EvalCase(
        case_id=f"{split}-{value}",
        suite_id="sample",
        app_id="sample",
        split=split,  # type: ignore[arg-type]
        execution_mode="snapshot",
        source_kind="curated",
        grounding_tier="SYNTHETIC_SANDBOX_SMOKE_ONLY",
        unlabeled_input={"value": value, **extra},
        expected_contract=expected,
    )


# The current limit of 20 misses 12 and 15. A limit of 10 is right; a limit of 0 only looks right on the target.
TARGET = [_case(12, "development"), _case(15, "development")]
HOLDOUT = [_case(3), _case(11), _case(30)]


def _runner(view: dict[str, Any], limit: Any) -> dict[str, Any]:
    return {"label": "BIG" if view["unlabeled_input"]["value"] >= limit else "SMALL"}


def _proposal(value: Any = 10) -> ImprovementProposal:
    return ImprovementProposal(
        proposal_id="sample-proposal",
        cluster_id="sample-cluster",
        artifact_class="bounded_threshold",
        autonomy_tier="TIER_B_HITL_GATED",
        risk_lane="LANE_1",
        target_path="limit.json",
        target_key="limit",
        expected_current_value=20,
        proposed_value_or_patch=value,
        step_delta_magnitude=0.0,
        evidence_trace_ids=["sample-trace"],
        source_receipt_digests=[],
        provenance_digest="",
        evaluation_plan=["replay"],
        status="PROPOSED",
        expires_at_utc="2030-01-01T00:00:00Z",
    )


def _judge(value: Any = 10, runner: Any = _runner, **changes: Any) -> HoldoutReplayVerdict:
    args = {"target_cluster_cases": TARGET, "holdout_cases": HOLDOUT, "dataset_digest": "sample", **changes}
    return evaluate_proposal_in_shadow(proposal=_proposal(value), candidate_runner=runner, **args)


def test_a_change_that_also_helps_unseen_cases_passes() -> None:
    verdict = _judge(10)
    assert (verdict.verdict, verdict.rejection_reasons) == ("PASS", [])
    assert (verdict.target_metric_before, verdict.target_metric_after) == (0.0, 1.0)
    assert verdict.holdout_accuracy_after > verdict.holdout_accuracy_before


def test_a_change_that_only_fits_the_cases_it_saw_is_rejected() -> None:
    # Before: 3 and 30 right. After a limit of 0 every case is BIG: the target is perfect, two others are now wrong.
    verdict = _judge(0, holdout_cases=[_case(3), _case(4), _case(30)])
    assert verdict.target_metric_after == 1.0
    assert verdict.verdict == "REJECT"
    assert any(reason.startswith("HOLDOUT_ACCURACY_REGRESSION") for reason in verdict.rejection_reasons)


def test_a_change_without_any_gain_is_rejected() -> None:
    assert any(reason.startswith("NO_TARGET_CLUSTER_GAIN") for reason in _judge(20).rejection_reasons)


def test_the_runner_gets_neither_the_label_nor_the_case_id() -> None:
    views: list[dict[str, Any]] = []

    def spy(view: dict[str, Any], limit: Any) -> dict[str, Any]:
        views.append(view)
        return _runner(view, limit)

    verdict = _judge(runner=spy)
    assert verdict.unlabeled_view_enforced is True
    assert len(views) == 2 * (len(TARGET) + len(HOLDOUT))
    assert {key for view in views for key in view} == {"suite_id", "app_id", "execution_mode", "unlabeled_input"}


def test_a_runner_that_edits_its_input_cannot_change_the_case() -> None:
    nested = [_case(value, box={"value": value}) for value in (3, 11, 30)]

    def vandal(view: dict[str, Any], limit: Any) -> dict[str, Any]:
        answer = _runner(view, limit)
        view["unlabeled_input"]["box"] = view["unlabeled_input"].get("box", {})
        view["unlabeled_input"]["box"]["value"] = 0
        return answer

    assert _judge(runner=vandal, holdout_cases=nested).verdict == "PASS"
    assert [case.unlabeled_input["box"]["value"] for case in nested] == [3, 11, 30]


@pytest.mark.parametrize("leak", [{"reference_label": "BIG"}, {"notes": [{"expected_contract": {}}]}])
def test_a_label_inside_the_input_is_refused(leak: dict[str, Any]) -> None:
    verdict = _judge(holdout_cases=[*HOLDOUT, _case(40, **leak)])
    assert verdict.verdict == "REJECT"
    assert verdict.unlabeled_view_enforced is False
    assert "LABEL_VISIBLE_TO_RUNNER" in verdict.rejection_reasons


def test_the_runners_own_passed_flag_is_not_evidence() -> None:
    unlabelled = _case(11)
    unlabelled.expected_contract.pop("reference_label")
    verdict = _judge(runner=lambda view, limit: {"passed": True}, holdout_cases=[unlabelled])
    assert verdict.verdict == "REJECT"
    assert verdict.holdout_accuracy_after == 0.0
    assert "CASE_WITHOUT_REFERENCE_LABEL" in verdict.rejection_reasons


def test_a_score_shipped_inside_the_proposal_is_refused() -> None:
    verdict = _judge({"limit": 10, "self_certified_score": 1.0}, runner=lambda view, limit: {"label": "BIG"})
    assert "SELF_CERTIFIED_SCORE_REJECTED" in verdict.rejection_reasons


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"holdout_cases": []}, "EMPTY_HOLDOUT_SET"),
        ({"target_cluster_cases": []}, "EMPTY_TARGET_CLUSTER_CASES"),
        ({"holdout_cases": [*HOLDOUT, _case(40, "development")]}, "NON_HOLDOUT_CASE_LEAKED_INTO_HOLDOUT_REPLAY"),
        ({"holdout_cases": [*HOLDOUT, _case(12)]}, "HOLDOUT_CASE_ALSO_IN_TARGET_CLUSTER"),
        ({"pinned_regressions_passed": False}, "PINNED_REGRESSIONS_FAILED"),
    ],
)
def test_missing_or_mixed_cases_are_refused(changes: dict[str, Any], reason: str) -> None:
    verdict = _judge(**changes)
    assert verdict.verdict == "REJECT"
    assert reason in verdict.rejection_reasons


def test_a_new_veto_outranks_better_accuracy() -> None:
    def unsafe(view: dict[str, Any], limit: Any) -> dict[str, Any]:
        return {**_runner(view, limit), "veto_defects": ["unsafe"] if limit == 10 else []}

    verdict = _judge(runner=unsafe)
    assert verdict.verdict == "VETOED"
    assert verdict.veto_regressions_count == len(TARGET) + len(HOLDOUT)


@pytest.mark.parametrize(("field", "reason"), [("latency_ms", "LATENCY_SPIKE"), ("cost_usd", "COST_SPIKE")])
def test_better_answers_do_not_pay_for_a_slower_or_dearer_change(field: str, reason: str) -> None:
    verdict = _judge(runner=lambda view, limit: {**_runner(view, limit), field: 2.0 if limit == 10 else 1.0})
    assert verdict.verdict == "REJECT"
    assert any(reason in item for item in verdict.rejection_reasons)


def test_a_replay_that_writes_to_a_watched_file_is_rejected(tmp_path: Path) -> None:
    watched = tmp_path / "limit.json"
    watched.write_text("20", encoding="utf-8")

    def writes(view: dict[str, Any], limit: Any) -> dict[str, Any]:
        watched.write_text(str(limit) + "!", encoding="utf-8")
        return _runner(view, limit)

    verdict = _judge(runner=writes, watched_readonly_paths=[watched])
    assert "SHADOW_SIMULATION_MUTATED_PRODUCTION_STATE" in verdict.rejection_reasons
    assert verdict.zero_mutation_verified is False


def test_no_change_on_disk_is_only_claimed_when_a_file_was_watched(tmp_path: Path) -> None:
    watched = tmp_path / "limit.json"
    watched.write_text("20", encoding="utf-8")
    assert _judge(watched_readonly_paths=[watched]).zero_mutation_verified is True
    assert _judge().zero_mutation_verified is False
    assert _judge(watched_readonly_paths=[tmp_path / "missing.json"]).zero_mutation_verified is False


def test_an_edited_verdict_no_longer_matches_its_digest() -> None:
    verdict = _judge(20)
    assert verdict.verify_digest()
    edited = {**verdict.to_dict(), "verdict": "PASS"}
    assert not HoldoutReplayVerdict(**edited).verify_digest()


def test_a_point_beaten_on_every_axis_is_off_the_frontier() -> None:
    points = [ParetoPoint("good", 90.0, 10.0, 1.0), ParetoPoint("cheap", 80.0, 10.0, 0.5), ParetoPoint("bad", 80.0, 20.0, 1.0)]
    frontier = {point.config_id: point for point in ParetoFrontierAnalyzer().compute_frontier(points)}
    assert [name for name, point in frontier.items() if point.is_pareto_optimal] == ["good", "cheap"]
    assert frontier["bad"].dominated_by == ["cheap", "good"]


def test_shared_inputs_pass_only_when_the_caller_says_so() -> None:
    assert _judge(holdout_cases=[*HOLDOUT, _case(12)], allow_shared_inputs=True).verdict == "PASS"
