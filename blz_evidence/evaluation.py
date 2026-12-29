"""Layer 3 — Generalized evaluation & acceptance protocol kinds.

Extends ``blz-evidence`` beyond ML statistical comparisons to ALL BlazerOps
workloads under ONE canonical envelope (``schema_version``, ``evidence_hash``,
``bom_ref``, ``data_profile_ref``, ``required_attestation``/``observed_attestation``,
and 3-valued ``Verdict``):

- ``rule_and_invariant``: deterministic reconciliation, schema, invariant, and
  golden-assertion checks for non-ML analysis (e.g. FMG remediation).
- ``generalisation_swap``: one-node shared-kernel swap verdicts mapped onto
  ``PASS | FAIL | INSUFFICIENT_EVIDENCE`` while preserving exact swap verdicts
  for Adopt offers.
- ``human_critique``: typed human correctness review bound to a ``BomNode`` and
  ``data_profile_ref``.

Adoption telemetry is explicitly forbidden from this enum: adoption never
writes an acceptance record and never passes an acceptance rule.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from blz_evidence.acceptance import (
    ATTESTATION_INSUFFICIENT,
    IDENTITIES_CHANGED,
    ArtifactRef,
    Attempt,
    BomRef,
    Verdict,
    VERDICT_UNSPECIFIED,
    canonical_bytes,
    parse_bom_ref,
)
from blz_evidence.bom import SCHEMA_VERSION
from blz_evidence.proof import (
    AttestationLevel,
    Cost,
    attestation_satisfies,
    parse_attestation_level,
    parse_cost,
)


class ProtocolKind(str, Enum):
    """Registered correctness evaluation kinds. Adoption is deliberately excluded."""

    STATISTICAL_COMPARISON = "statistical_comparison"
    RULE_AND_INVARIANT = "rule_and_invariant"
    GENERALISATION_SWAP = "generalisation_swap"
    HUMAN_CRITIQUE = "human_critique"

    def __str__(self) -> str:
        return self.value


class RewardAuthority(str, Enum):
    """Authority class of an evaluation signal (separates deterministic verifiers from proxy judges).

    Lattice: ``verified > human > advisory_llm``. Automated search loops or
    knowledge-condensing gates that set ``required_reward_authority=verified``
    fail closed whenever an outcome was produced by an advisory LLM judge.
    """

    VERIFIED = "verified"
    HUMAN = "human"
    ADVISORY_LLM = "advisory_llm"

    def __str__(self) -> str:
        return self.value


_REWARD_AUTHORITY_RANK: dict[RewardAuthority, int] = {
    RewardAuthority.ADVISORY_LLM: 1,
    RewardAuthority.HUMAN: 2,
    RewardAuthority.VERIFIED: 3,
}


def parse_reward_authority(raw: Any) -> RewardAuthority:
    """Parse a non-empty reward authority value; invalid or empty values raise ValueError."""
    if isinstance(raw, RewardAuthority):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return RewardAuthority(raw.strip())
        except ValueError:
            pass
    raise ValueError(f"unsupported reward_authority {raw!r}")


def reward_authority_satisfies(
    observed: RewardAuthority | None, required: RewardAuthority
) -> bool:
    """Return True iff ``observed`` meets or exceeds ``required`` in the authority lattice."""
    if observed is None:
        return False
    return _REWARD_AUTHORITY_RANK[observed] >= _REWARD_AUTHORITY_RANK[required]


# Generalized reason codes
RULE_CHECK_MISSING = "rule_check_missing"
RULE_CHECK_DUPLICATE = "rule_check_duplicate"
RULE_SUPPORT_BELOW_MINIMUM = "rule_support_below_minimum"
RULE_CHECK_FAILED = "rule_check_failed"
ALL_REQUIRED_RULES_PASSED = "all_required_rules_passed"
SWAP_VERDICT_PASSED = "swap_verdict_passed"
SWAP_VERDICT_FAILED = "swap_verdict_failed"
SWAP_VERDICT_INCONCLUSIVE = "swap_verdict_inconclusive"
HUMAN_CRITIQUE_RECORDED = "human_critique_recorded"
HUMAN_CRITIQUE_MISSING = "human_critique_missing"
REWARD_AUTHORITY_INSUFFICIENT = "reward_authority_insufficient"

# Exact verdict vocabulary for one-node kernel swap evaluations
SWAP_PASS_VERDICTS = frozenset({"same_outputs", "no_worse", "better"})
SWAP_FAIL_VERDICTS = frozenset({"worse", "failed"})
SWAP_INSUFFICIENT_VERDICTS = frozenset({
    "incompatible", "not_judged", "over_budget", "compute_unavailable",
    "stale", "error", "unstable",
})
ALL_SWAP_VERDICTS = SWAP_PASS_VERDICTS | SWAP_FAIL_VERDICTS | SWAP_INSUFFICIENT_VERDICTS

RULE_CHECK_KINDS = frozenset({"invariant", "reconciliation", "golden_match", "schema"})


@dataclass(frozen=True)
class RuleCheckSpec:
    """One predeclared deterministic rule or invariant check."""

    check_id: str
    kind: str = "invariant"
    required: bool = True
    min_support: int = 1
    tolerance: float | None = None

    def __post_init__(self) -> None:
        if not self.check_id:
            raise ValueError("check_id must be non-empty")
        if self.kind not in RULE_CHECK_KINDS:
            raise ValueError(f"unknown rule check kind {self.kind!r}")
        if self.min_support < 0:
            raise ValueError("min_support must be non-negative")

    def to_manifest(self) -> dict:
        out: dict[str, Any] = {
            "check_id": self.check_id,
            "kind": self.kind,
            "required": self.required,
            "min_support": str(self.min_support),
        }
        if self.tolerance is not None:
            out["tolerance"] = float(self.tolerance)
        return out


@dataclass(frozen=True)
class RuleCheckOutcome:
    """Observed result of one deterministic check."""

    check_id: str
    passed: bool
    support_n: int = 0
    observed: Any = None
    expected: Any = None
    detail: str = ""

    def to_manifest(self) -> dict:
        out: dict[str, Any] = {
            "check_id": self.check_id,
            "passed": self.passed,
            "support_n": str(self.support_n),
        }
        if self.observed is not None:
            out["observed"] = self.observed
        if self.expected is not None:
            out["expected"] = self.expected
        if self.detail:
            out["detail"] = self.detail
        return out


@dataclass(frozen=True)
class GeneralisationSwapSpec:
    """Frozen specification of a one-node shared-kernel swap evaluation."""

    kernel_id: str
    baseline_version_id: str
    candidate_version_id: str
    target_pipeline_id: str
    swap_node_key: str

    def to_manifest(self) -> dict:
        return {
            "kernel_id": self.kernel_id,
            "baseline_version_id": self.baseline_version_id,
            "candidate_version_id": self.candidate_version_id,
            "target_pipeline_id": self.target_pipeline_id,
            "swap_node_key": self.swap_node_key,
        }


@dataclass(frozen=True)
class GeneralisationSwapOutcome:
    """Measured outcome of a generalisation swap test."""

    swap_verdict: str
    detail: str = ""
    reward_authority: RewardAuthority | None = None

    def __post_init__(self) -> None:
        if self.swap_verdict not in ALL_SWAP_VERDICTS:
            raise ValueError(f"unknown swap_verdict {self.swap_verdict!r}")
        if self.reward_authority is not None:
            object.__setattr__(
                self, "reward_authority", parse_reward_authority(self.reward_authority)
            )

    def to_manifest(self) -> dict:
        out: dict[str, Any] = {"swap_verdict": self.swap_verdict}
        if self.detail:
            out["detail"] = self.detail
        if self.reward_authority is not None:
            out["reward_authority"] = self.reward_authority.value
        return out


@dataclass(frozen=True)
class HumanCritiqueSpec:
    """Frozen specification of a human correctness critique."""

    critique_id: str
    reviewer_actor_id: str
    target_node_key: str
    criterion: str

    def to_manifest(self) -> dict:
        return {
            "critique_id": self.critique_id,
            "reviewer_actor_id": self.reviewer_actor_id,
            "target_node_key": self.target_node_key,
            "criterion": self.criterion,
        }


@dataclass(frozen=True)
class HumanCritiqueOutcome:
    """Typed correctness judgement from a human reviewer."""

    judgement: Verdict
    rationale: str = ""

    def to_manifest(self) -> dict:
        out = {"judgement": self.judgement.value}
        if self.rationale:
            out["rationale"] = self.rationale
        return out


@dataclass
class EvaluationManifest:
    """Generalized Layer 3 manifest for non-statistical evaluation protocols."""

    protocol_id: str
    protocol_version: str
    protocol_kind: ProtocolKind
    subject: ArtifactRef
    bom_ref: BomRef | None = None
    data_profile_ref: str = ""
    required_attestation: AttestationLevel = AttestationLevel.PLATFORM_ATTESTED
    required_reward_authority: RewardAuthority | None = None
    rule_checks: list[RuleCheckSpec] = field(default_factory=list)
    swap_spec: GeneralisationSwapSpec | None = None
    critique_spec: HumanCritiqueSpec | None = None

    def __post_init__(self) -> None:
        if isinstance(self.protocol_kind, str) and not isinstance(self.protocol_kind, ProtocolKind):
            try:
                self.protocol_kind = ProtocolKind(self.protocol_kind)
            except ValueError:
                raise ValueError(f"unsupported protocol_kind {self.protocol_kind!r}") from None
        if self.required_reward_authority is not None:
            self.required_reward_authority = parse_reward_authority(self.required_reward_authority)
        if self.protocol_kind is ProtocolKind.STATISTICAL_COMPARISON:
            raise ValueError(
                "statistical_comparison uses AcceptanceManifest / acceptance.decide, not EvaluationManifest"
            )
        if self.protocol_kind is ProtocolKind.RULE_AND_INVARIANT:
            if not self.rule_checks:
                raise ValueError("rule_and_invariant manifest requires at least one RuleCheckSpec")
            if not any(c.required for c in self.rule_checks):
                raise ValueError("rule_and_invariant manifest requires at least one required=True RuleCheckSpec")
            seen_ids: set[str] = set()
            for c in self.rule_checks:
                if c.check_id in seen_ids:
                    raise ValueError(f"duplicate rule check_id {c.check_id!r} in manifest")
                seen_ids.add(c.check_id)
        if self.protocol_kind is ProtocolKind.GENERALISATION_SWAP and self.swap_spec is None:
            raise ValueError("generalisation_swap manifest requires swap_spec")
        if self.protocol_kind is ProtocolKind.HUMAN_CRITIQUE and self.critique_spec is None:
            raise ValueError("human_critique manifest requires critique_spec")

    def to_manifest(self) -> dict:
        out: dict[str, Any] = {
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "protocol_kind": self.protocol_kind.value,
            "subject": {"id": self.subject.id, "content_hash": self.subject.content_hash},
            "required_attestation": self.required_attestation.value,
        }
        if self.bom_ref is not None:
            out["bom_ref"] = self.bom_ref.to_manifest()
        if self.data_profile_ref:
            out["data_profile_ref"] = self.data_profile_ref
        if self.required_reward_authority is not None:
            out["required_reward_authority"] = self.required_reward_authority.value
        if self.rule_checks:
            out["rule_checks"] = [c.to_manifest() for c in self.rule_checks]
        if self.swap_spec is not None:
            out["swap_spec"] = self.swap_spec.to_manifest()
        if self.critique_spec is not None:
            out["critique_spec"] = self.critique_spec.to_manifest()
        return out


@dataclass
class EvaluationEvidence:
    """Attestation & integrity facts accompanying a generalized evaluation."""

    identities_match: bool = True
    observed_attestation: AttestationLevel = AttestationLevel.UNATTESTED
    prior_verdicts_for_protocol: int = 0
    rule_outcomes: list[RuleCheckOutcome] = field(default_factory=list)
    swap_outcome: GeneralisationSwapOutcome | None = None
    critique_outcome: HumanCritiqueOutcome | None = None

    def to_manifest(self) -> dict:
        out: dict[str, Any] = {
            "identities_match": self.identities_match,
            "observed_attestation": self.observed_attestation.value,
            "prior_verdicts_for_protocol": str(self.prior_verdicts_for_protocol),
        }
        if self.rule_outcomes:
            out["rule_outcomes"] = [o.to_manifest() for o in self.rule_outcomes]
        if self.swap_outcome is not None:
            out["swap_outcome"] = self.swap_outcome.to_manifest()
        if self.critique_outcome is not None:
            out["critique_outcome"] = self.critique_outcome.to_manifest()
        return out


def evaluation_hash(manifest: EvaluationManifest) -> str:
    """``sha256:<hex>`` of the generalized manifest's canonical JSON."""
    return "sha256:" + hashlib.sha256(canonical_bytes(manifest.to_manifest())).hexdigest()


def _observed_reward_authority(
    manifest: EvaluationManifest, evidence: EvaluationEvidence
) -> RewardAuthority | None:
    if manifest.protocol_kind is ProtocolKind.RULE_AND_INVARIANT:
        return RewardAuthority.VERIFIED
    if manifest.protocol_kind is ProtocolKind.HUMAN_CRITIQUE:
        return RewardAuthority.HUMAN if evidence.critique_outcome is not None else None
    if manifest.protocol_kind is ProtocolKind.GENERALISATION_SWAP:
        return evidence.swap_outcome.reward_authority if evidence.swap_outcome is not None else None
    return None


def decide_evaluation(
    manifest: EvaluationManifest, evidence: EvaluationEvidence
) -> tuple[Verdict, list[str]]:
    """Reference decision rule across ``rule_and_invariant``, ``generalisation_swap``,
    and ``human_critique``."""
    unfit: list[str] = []
    if not evidence.identities_match:
        unfit.append(IDENTITIES_CHANGED)
    if not attestation_satisfies(evidence.observed_attestation, manifest.required_attestation):
        unfit.append(ATTESTATION_INSUFFICIENT)
    if manifest.required_reward_authority is not None:
        observed_authority = _observed_reward_authority(manifest, evidence)
        if not reward_authority_satisfies(observed_authority, manifest.required_reward_authority):
            unfit.append(REWARD_AUTHORITY_INSUFFICIENT)
    if unfit:
        return Verdict.INSUFFICIENT_EVIDENCE, unfit

    if manifest.protocol_kind is ProtocolKind.RULE_AND_INVARIANT:
        by_id: dict[str, RuleCheckOutcome] = {}
        duplicate_ids: set[str] = set()
        for o in evidence.rule_outcomes:
            if o.check_id in by_id:
                duplicate_ids.add(o.check_id)
            else:
                by_id[o.check_id] = o
        if duplicate_ids:
            return Verdict.INSUFFICIENT_EVIDENCE, [RULE_CHECK_DUPLICATE]
        insufficient: list[str] = []
        failed: list[str] = []
        for spec in manifest.rule_checks:
            if not spec.required:
                continue
            outcome = by_id.get(spec.check_id)
            if outcome is None:
                insufficient.append(RULE_CHECK_MISSING)
                continue
            if outcome.support_n < spec.min_support:
                insufficient.append(RULE_SUPPORT_BELOW_MINIMUM)
                continue
            if not outcome.passed:
                failed.append(RULE_CHECK_FAILED)
        if failed:
            return Verdict.FAIL, sorted(set(failed))
        if insufficient:
            return Verdict.INSUFFICIENT_EVIDENCE, sorted(set(insufficient))
        return Verdict.PASS, [ALL_REQUIRED_RULES_PASSED]

    if manifest.protocol_kind is ProtocolKind.GENERALISATION_SWAP:
        if evidence.swap_outcome is None:
            return Verdict.INSUFFICIENT_EVIDENCE, [SWAP_VERDICT_INCONCLUSIVE]
        sv = evidence.swap_outcome.swap_verdict
        if sv in SWAP_PASS_VERDICTS:
            return Verdict.PASS, [SWAP_VERDICT_PASSED]
        if sv in SWAP_FAIL_VERDICTS:
            return Verdict.FAIL, [SWAP_VERDICT_FAILED]
        return Verdict.INSUFFICIENT_EVIDENCE, [SWAP_VERDICT_INCONCLUSIVE]

    if manifest.protocol_kind is ProtocolKind.HUMAN_CRITIQUE:
        if evidence.critique_outcome is None:
            return Verdict.INSUFFICIENT_EVIDENCE, [HUMAN_CRITIQUE_MISSING]
        return evidence.critique_outcome.judgement, [HUMAN_CRITIQUE_RECORDED]

    raise ValueError(f"decide_evaluation does not handle {manifest.protocol_kind!r}; use acceptance.decide")


@dataclass
class EvaluationRecord:
    """Canonical Layer 3 record for generalized evaluation protocols."""

    manifest: EvaluationManifest
    evidence: EvaluationEvidence
    attempt: Attempt = field(default_factory=Attempt)
    verdict: Verdict | None = None
    reasons: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    cost: Cost | None = None
    decided_at: str = ""
    evidence_hash: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.evidence_hash:
            self.evidence_hash = evaluation_hash(self.manifest)

    def to_manifest(self) -> dict:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "evidence_hash": self.evidence_hash,
            "manifest": self.manifest.to_manifest(),
            "attempt": {
                "number": str(self.attempt.number),
                "pipeline_run_id": self.attempt.pipeline_run_id,
                "node_key": self.attempt.node_key,
                "component_run_id": self.attempt.component_run_id,
            },
            "evidence": self.evidence.to_manifest(),
            "verdict": self.verdict.value if self.verdict else VERDICT_UNSPECIFIED,
            "reasons": list(self.reasons),
            "limitations": list(self.limitations),
        }
        if self.cost is not None:
            out["cost"] = self.cost.to_manifest()
        out["decided_at"] = self.decided_at
        return out


def judge_evaluation(
    manifest: EvaluationManifest, evidence: EvaluationEvidence, **record_fields
) -> EvaluationRecord:
    verdict, reasons = decide_evaluation(manifest, evidence)
    return EvaluationRecord(
        manifest=manifest, evidence=evidence, verdict=verdict, reasons=reasons, **record_fields
    )


def verify_evaluation(record: EvaluationRecord) -> list[str]:
    problems: list[str] = []
    if record.evidence_hash != evaluation_hash(record.manifest):
        problems.append("evidence_hash does not match the manifest")
    if record.verdict is not None:
        verdict, reasons = decide_evaluation(record.manifest, record.evidence)
        if verdict != record.verdict:
            problems.append(f"verdict {record.verdict.value} is not the rule's {verdict.value}")
        elif reasons != record.reasons:
            problems.append(f"reasons {record.reasons} are not the rule's {reasons}")
    return problems


def _parse_swap_spec(doc: dict | None) -> GeneralisationSwapSpec | None:
    if doc is None:
        return None
    if not isinstance(doc, dict):
        raise ValueError("swap_spec must be a mapping")
    return GeneralisationSwapSpec(
        kernel_id=doc["kernel_id"],
        baseline_version_id=doc["baseline_version_id"],
        candidate_version_id=doc["candidate_version_id"],
        target_pipeline_id=doc["target_pipeline_id"],
        swap_node_key=doc["swap_node_key"],
    )


def _parse_critique_spec(doc: dict | None) -> HumanCritiqueSpec | None:
    if doc is None:
        return None
    if not isinstance(doc, dict):
        raise ValueError("critique_spec must be a mapping")
    return HumanCritiqueSpec(
        critique_id=doc["critique_id"],
        reviewer_actor_id=doc["reviewer_actor_id"],
        target_node_key=doc["target_node_key"],
        criterion=doc["criterion"],
    )


def _parse_swap_outcome(doc: dict | None) -> GeneralisationSwapOutcome | None:
    if doc is None:
        return None
    if not isinstance(doc, dict):
        raise ValueError("swap_outcome must be a mapping")
    reward_authority: RewardAuthority | None = None
    if "reward_authority" in doc:
        raw_auth = doc["reward_authority"]
        if not isinstance(raw_auth, str) or not raw_auth.strip():
            raise ValueError(
                f"reward_authority must be a non-empty authority level, got {raw_auth!r}"
            )
        reward_authority = parse_reward_authority(raw_auth)
    return GeneralisationSwapOutcome(
        swap_verdict=doc["swap_verdict"],
        detail=doc.get("detail", ""),
        reward_authority=reward_authority,
    )


def parse_evaluation_record(doc: dict) -> EvaluationRecord:
    try:
        m = doc["manifest"]
        kind = ProtocolKind(m["protocol_kind"])
        if "required_attestation" in m:
            raw_req = m["required_attestation"]
            if not isinstance(raw_req, str) or not raw_req.strip():
                raise ValueError(
                    f"required_attestation must be a non-empty attestation level, got {raw_req!r}"
                )
            req_att = parse_attestation_level(raw_req)
        else:
            req_att = AttestationLevel.PLATFORM_ATTESTED
        req_reward_auth: RewardAuthority | None = None
        if "required_reward_authority" in m:
            raw_rra = m["required_reward_authority"]
            if not isinstance(raw_rra, str) or not raw_rra.strip():
                raise ValueError(
                    f"required_reward_authority must be a non-empty authority level, got {raw_rra!r}"
                )
            req_reward_auth = parse_reward_authority(raw_rra)
        manifest = EvaluationManifest(
            protocol_id=m["protocol_id"],
            protocol_version=m["protocol_version"],
            protocol_kind=kind,
            subject=ArtifactRef(
                id=m["subject"]["id"],
                content_hash=m["subject"].get("content_hash", ""),
            ),
            bom_ref=parse_bom_ref(m.get("bom_ref")),
            data_profile_ref=m.get("data_profile_ref", ""),
            required_attestation=req_att,
            required_reward_authority=req_reward_auth,
            rule_checks=[
                RuleCheckSpec(
                    check_id=c["check_id"],
                    kind=c.get("kind", "invariant"),
                    required=bool(c.get("required", True)),
                    min_support=int(c.get("min_support", 1)),
                    tolerance=None if c.get("tolerance") is None else float(c["tolerance"]),
                )
                for c in m.get("rule_checks", [])
            ],
            swap_spec=_parse_swap_spec(m.get("swap_spec")),
            critique_spec=_parse_critique_spec(m.get("critique_spec")),
        )
        e = doc["evidence"]
        raw_identities = e["identities_match"]
        if not isinstance(raw_identities, bool):
            raise ValueError(f"identities_match must be a bool, got {raw_identities!r}")
        evidence = EvaluationEvidence(
            identities_match=raw_identities,
            observed_attestation=parse_attestation_level(e.get("observed_attestation")),
            prior_verdicts_for_protocol=int(e.get("prior_verdicts_for_protocol", 0)),
            rule_outcomes=[
                RuleCheckOutcome(
                    check_id=o["check_id"],
                    passed=bool(o["passed"]),
                    support_n=int(o.get("support_n", 0)),
                    observed=o.get("observed"),
                    expected=o.get("expected"),
                    detail=o.get("detail", ""),
                )
                for o in e.get("rule_outcomes", [])
            ],
            swap_outcome=_parse_swap_outcome(e.get("swap_outcome")),
            critique_outcome=(
                None
                if e.get("critique_outcome") is None
                else HumanCritiqueOutcome(
                    judgement=Verdict(e["critique_outcome"]["judgement"]),
                    rationale=e["critique_outcome"].get("rationale", ""),
                )
            ),
        )
        raw_v = doc.get("verdict", VERDICT_UNSPECIFIED)
        verdict = None if raw_v == VERDICT_UNSPECIFIED else Verdict(raw_v)
        a = doc.get("attempt", {})
        version = doc.get("schema_version") or doc.get("csdp_version") or SCHEMA_VERSION
        return EvaluationRecord(
            manifest=manifest,
            evidence=evidence,
            attempt=Attempt(
                number=int(a.get("number", 1)),
                pipeline_run_id=a.get("pipeline_run_id", ""),
                node_key=a.get("node_key", ""),
                component_run_id=a.get("component_run_id", ""),
            ),
            verdict=verdict,
            reasons=list(doc.get("reasons", [])),
            limitations=list(doc.get("limitations", [])),
            cost=parse_cost(doc.get("cost")),
            decided_at=doc.get("decided_at", ""),
            evidence_hash=doc["evidence_hash"],
            schema_version=str(version),
        )
    except KeyError as exc:
        raise ValueError(f"evaluation record missing required field: {exc}") from exc


__all__ = [
    "ALL_REQUIRED_RULES_PASSED", "ALL_SWAP_VERDICTS", "HUMAN_CRITIQUE_MISSING",
    "HUMAN_CRITIQUE_RECORDED", "REWARD_AUTHORITY_INSUFFICIENT",
    "RULE_CHECK_DUPLICATE", "RULE_CHECK_FAILED",
    "RULE_CHECK_KINDS", "RULE_CHECK_MISSING", "RULE_SUPPORT_BELOW_MINIMUM",
    "SWAP_FAIL_VERDICTS", "SWAP_INSUFFICIENT_VERDICTS", "SWAP_PASS_VERDICTS",
    "SWAP_VERDICT_FAILED", "SWAP_VERDICT_INCONCLUSIVE", "SWAP_VERDICT_PASSED",
    "EvaluationEvidence", "EvaluationManifest", "EvaluationRecord",
    "GeneralisationSwapOutcome", "GeneralisationSwapSpec",
    "HumanCritiqueOutcome", "HumanCritiqueSpec", "ProtocolKind",
    "RewardAuthority", "RuleCheckOutcome", "RuleCheckSpec",
    "decide_evaluation", "evaluation_hash", "judge_evaluation",
    "parse_evaluation_record", "parse_reward_authority",
    "reward_authority_satisfies", "verify_evaluation",
]
