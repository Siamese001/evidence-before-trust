"""Contracts for a proposed change: the cases it is replayed on, the proposal, and the verdict.

Frozen dataclasses with a SHA-256 digest over their own content. The digest shows that a record was altered by
accident or by careless editing; it is not a signature, so whoever can write the record can also recompute it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Mapping

from apps_eval.contracts.app_ids import EXTENDED_EVAL_APPS
from apps_eval.contracts.digests import canonical_sha256, stable_id, verify_canonical_digest

GroundingTier = Literal[
    "LIVE_CORPUS_GROUNDED",
    "OFFLINE_BENCHMARK_GROUNDED",
    "SYNTHETIC_SANDBOX_SMOKE_ONLY",
]
ExecutionModeV2 = Literal["snapshot", "cassette_replay", "live_authorized"]
EvalSplit = Literal["development", "holdout", "pinned_regression"]
AutonomyTier = Literal["TIER_A_AUTO_APPLY", "TIER_B_HITL_GATED", "TIER_C_PR_ONLY"]
RiskLaneName = Literal["LANE_0", "LANE_1", "LANE_2"]
ArtifactClass = Literal[
    "repair_hint",
    "trajectory_exemplar",
    "bounded_threshold",
    "routing_weight",
    "prompt_prior",
    "regression_case_pin",
    "prompt_template",
    "validator_or_code",
    "governance_or_schema",
]

CONTRACT_EVAL_CASE = "urn:agents:eval:eval-case:1.0.0"
CONTRACT_IMPROVEMENT_PROPOSAL = "urn:agents:learning:improvement-proposal:1.0.0"
CONTRACT_HOLDOUT_VERDICT = "urn:agents:learning:holdout-replay-verdict:1.0.0"


def utc_now_iso() -> str:
    """Return canonical ISO-8601 UTC timestamp with Z suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _reject_extra_keys(data: Mapping[str, Any], allowed: set[str], cls_name: str) -> None:
    extra = sorted(set(data.keys()) - allowed)
    if extra:
        raise ValueError(f"{cls_name} rejects unknown schema keys (additionalProperties=false): {extra}")


@dataclass(frozen=True)
class EvalCase:
    """Canonical evaluation case with strict label-isolation unlabeled_view."""

    case_id: str
    suite_id: str
    app_id: str
    split: EvalSplit
    execution_mode: ExecutionModeV2
    source_kind: Literal[
        "curated",
        "online_eval_failure",
        "hitl_override",
        "operator_correction",
        "bug_fix_pin",
    ]
    grounding_tier: GroundingTier
    unlabeled_input: dict[str, Any]
    expected_contract: dict[str, Any]
    locked_split: bool = False
    source_trace_id: str | None = None
    watch_prefixes: list[str] = field(default_factory=list)
    created_at_utc: str = field(default_factory=utc_now_iso)
    contract_id: str = CONTRACT_EVAL_CASE
    canonical_digest: str = ""

    def __post_init__(self) -> None:
        if self.app_id not in EXTENDED_EVAL_APPS:
            raise ValueError(f"Unsupported app_id in EvalCase: {self.app_id}")
        if not self.case_id:
            cid = stable_id(
                "case",
                self.source_kind,
                self.app_id,
                self.suite_id,
                self.unlabeled_input,
                length=20,
            )
            object.__setattr__(self, "case_id", cid)
        if not self.canonical_digest:
            digest = canonical_sha256(asdict(self), exclude_keys=("canonical_digest",))
            object.__setattr__(self, "canonical_digest", digest)

    @property
    def unlabeled_view(self) -> dict[str, Any]:
        """Expose strictly unlabeled inputs to prevent ground-truth label leakage."""
        return {
            "case_id": self.case_id,
            "suite_id": self.suite_id,
            "app_id": self.app_id,
            "execution_mode": self.execution_mode,
            "unlabeled_input": dict(self.unlabeled_input),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def verify_digest(self) -> bool:
        return verify_canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalCase:
        allowed = set(cls.__dataclass_fields__.keys())
        _reject_extra_keys(data, allowed, cls.__name__)
        return cls(**dict(data))


@dataclass(frozen=True)
class ImprovementProposal:
    """Governed candidate improvement synthesized from a FailureCluster."""

    proposal_id: str
    cluster_id: str
    artifact_class: ArtifactClass
    autonomy_tier: AutonomyTier
    risk_lane: RiskLaneName
    target_path: str
    target_key: str | None
    expected_current_value: Any
    proposed_value_or_patch: Any
    step_delta_magnitude: float
    evidence_trace_ids: list[str]
    source_receipt_digests: list[str]
    provenance_digest: str
    evaluation_plan: list[str]
    status: Literal[
        "PROPOSED",
        "SIMULATED_PASS",
        "SIMULATED_FAIL",
        "APPROVED",
        "APPLIED",
        "ROLLED_BACK",
        "REJECTED",
    ]
    expires_at_utc: str
    created_at_utc: str = field(default_factory=utc_now_iso)
    contract_id: str = CONTRACT_IMPROVEMENT_PROPOSAL
    canonical_digest: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_trace_ids:
            raise ValueError("ImprovementProposal requires at least one evidence_trace_id")
        if not self.evaluation_plan:
            raise ValueError("ImprovementProposal requires a non-empty evaluation_plan")
        if not self.canonical_digest:
            digest = canonical_sha256(asdict(self), exclude_keys=("canonical_digest",))
            object.__setattr__(self, "canonical_digest", digest)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def verify_digest(self) -> bool:
        return verify_canonical_digest(self.to_dict())


@dataclass(frozen=True)
class HoldoutReplayVerdict:
    """Zero-mutation shadow and locked holdout replay verdict for a candidate proposal."""

    verdict_id: str
    proposal_id: str
    proposal_digest: str
    dataset_digest: str
    zero_mutation_verified: bool
    unlabeled_view_enforced: bool
    target_cluster_cases: int
    target_metric_before: float
    target_metric_after: float
    holdout_cases_evaluated: int
    holdout_accuracy_before: float
    holdout_accuracy_after: float
    holdout_accuracy_delta: float
    pinned_regressions_passed: bool
    veto_regressions_count: int
    pareto_regression: bool
    latency_delta_pct: float
    cost_delta_pct: float
    verdict: Literal["PASS", "REJECT", "VETOED"]
    rejection_reasons: list[str] = field(default_factory=list)
    evaluated_at_utc: str = field(default_factory=utc_now_iso)
    contract_id: str = CONTRACT_HOLDOUT_VERDICT
    canonical_digest: str = ""

    def __post_init__(self) -> None:
        if not self.canonical_digest:
            digest = canonical_sha256(asdict(self), exclude_keys=("canonical_digest",))
            object.__setattr__(self, "canonical_digest", digest)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def verify_digest(self) -> bool:
        return verify_canonical_digest(self.to_dict())
