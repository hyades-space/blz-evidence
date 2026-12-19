"""Unit tests for Layer 3 generalized evaluation protocols (non-ML rules, swaps, critiques)."""
from __future__ import annotations

import pytest

from hyades_evidence import (
    ATTESTATION_INSUFFICIENT,
    ArtifactRef,
    AttestationLevel,
    BomRef,
    Cost,
    EvaluationEvidence,
    EvaluationManifest,
    GeneralisationSwapOutcome,
    GeneralisationSwapSpec,
    HumanCritiqueOutcome,
    HumanCritiqueSpec,
    ProtocolKind,
    RuleCheckOutcome,
    RuleCheckSpec,
    Verdict,
    decide_evaluation,
    judge_evaluation,
    parse_evaluation_record,
    verify_evaluation,
)
from hyades_evidence.evaluation import (
    ALL_REQUIRED_RULES_PASSED,
    RULE_CHECK_FAILED,
    RULE_CHECK_MISSING,
    RULE_SUPPORT_BELOW_MINIMUM,
    SWAP_VERDICT_FAILED,
    SWAP_VERDICT_INCONCLUSIVE,
    SWAP_VERDICT_PASSED,
)


def test_adoption_is_forbidden_as_evaluation_protocol_kind():
    with pytest.raises(ValueError, match="unsupported protocol_kind"):
        EvaluationManifest(
            protocol_id="usage-count",
            protocol_version="1",
            protocol_kind="adoption",  # type: ignore[arg-type]
            subject=ArtifactRef(id="art-1", content_hash="sha256:a1"),
        )


def test_rule_and_invariant_remediation_evaluation():
    manifest = EvaluationManifest(
        protocol_id="fmg-remediation-reconciliation",
        protocol_version="1",
        protocol_kind=ProtocolKind.RULE_AND_INVARIANT,
        subject=ArtifactRef(id="art-remediated-ledger", content_hash="sha256:ledger1"),
        bom_ref=BomRef(run_id="run-fmg-1", bom_digest="sha256:bom1"),
        data_profile_ref="perc:sha256:fmg-prof",
        required_attestation=AttestationLevel.PLATFORM_ATTESTED,
        rule_checks=[
            RuleCheckSpec(check_id="balance_zero_diff", kind="reconciliation", required=True, min_support=100, tolerance=0.0),
            RuleCheckSpec(check_id="schema_valid", kind="schema", required=True, min_support=100),
            RuleCheckSpec(check_id="advisory_note", kind="invariant", required=False, min_support=1),
        ],
    )

    # All required checks pass with platform_attested -> PASS
    ev_pass = EvaluationEvidence(
        identities_match=True,
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        rule_outcomes=[
            RuleCheckOutcome(check_id="balance_zero_diff", passed=True, support_n=500, observed=0.0, expected=0.0),
            RuleCheckOutcome(check_id="schema_valid", passed=True, support_n=500),
            RuleCheckOutcome(check_id="advisory_note", passed=False, support_n=500),
        ],
    )
    rec = judge_evaluation(manifest, ev_pass, cost=Cost(unit="usd", quantity=0.02, status="measured"))
    assert rec.verdict is Verdict.PASS
    assert rec.reasons == [ALL_REQUIRED_RULES_PASSED]
    assert verify_evaluation(rec) == []
    assert parse_evaluation_record(rec.to_manifest()) == rec

    # Weak attestation blocks PASS -> INSUFFICIENT_EVIDENCE
    ev_weak = EvaluationEvidence(
        identities_match=True,
        observed_attestation=AttestationLevel.SELF_ATTESTED,
        rule_outcomes=ev_pass.rule_outcomes,
    )
    v, reasons = decide_evaluation(manifest, ev_weak)
    assert v is Verdict.INSUFFICIENT_EVIDENCE
    assert reasons == [ATTESTATION_INSUFFICIENT]

    # Failed required check -> FAIL
    ev_fail = EvaluationEvidence(
        identities_match=True,
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        rule_outcomes=[
            RuleCheckOutcome(check_id="balance_zero_diff", passed=False, support_n=500, observed=12.5, expected=0.0),
            RuleCheckOutcome(check_id="schema_valid", passed=True, support_n=500),
        ],
    )
    assert decide_evaluation(manifest, ev_fail) == (Verdict.FAIL, [RULE_CHECK_FAILED])

    # Missing required check or support below minimum -> INSUFFICIENT_EVIDENCE
    ev_missing = EvaluationEvidence(
        identities_match=True,
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        rule_outcomes=[RuleCheckOutcome(check_id="balance_zero_diff", passed=True, support_n=10)],
    )
    v_m, r_m = decide_evaluation(manifest, ev_missing)
    assert v_m is Verdict.INSUFFICIENT_EVIDENCE
    assert set(r_m) == {RULE_CHECK_MISSING, RULE_SUPPORT_BELOW_MINIMUM}


@pytest.mark.parametrize(
    ("swap_verdict", "expected_verdict", "expected_reason"),
    [
        ("same_outputs", Verdict.PASS, SWAP_VERDICT_PASSED),
        ("no_worse", Verdict.PASS, SWAP_VERDICT_PASSED),
        ("better", Verdict.PASS, SWAP_VERDICT_PASSED),
        ("worse", Verdict.FAIL, SWAP_VERDICT_FAILED),
        ("failed", Verdict.FAIL, SWAP_VERDICT_FAILED),
        ("not_judged", Verdict.INSUFFICIENT_EVIDENCE, SWAP_VERDICT_INCONCLUSIVE),
        ("unstable", Verdict.INSUFFICIENT_EVIDENCE, SWAP_VERDICT_INCONCLUSIVE),
        ("over_budget", Verdict.INSUFFICIENT_EVIDENCE, SWAP_VERDICT_INCONCLUSIVE),
    ],
)
def test_generalisation_swap_verdict_mapping(swap_verdict, expected_verdict, expected_reason):
    manifest = EvaluationManifest(
        protocol_id="kernel-swap-v1",
        protocol_version="1",
        protocol_kind=ProtocolKind.GENERALISATION_SWAP,
        subject=ArtifactRef(id="code-v2", content_hash="sha256:code2"),
        bom_ref=BomRef(run_id="run-swap-1"),
        required_attestation=AttestationLevel.SELF_ATTESTED,
        swap_spec=GeneralisationSwapSpec(
            kernel_id="kern-1",
            baseline_version_id="v1",
            candidate_version_id="v2",
            target_pipeline_id="pipe-1",
            swap_node_key="score",
        ),
    )
    ev = EvaluationEvidence(
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        swap_outcome=GeneralisationSwapOutcome(swap_verdict=swap_verdict),
    )
    rec = judge_evaluation(manifest, ev)
    assert rec.verdict is expected_verdict
    assert rec.reasons == [expected_reason]
    assert verify_evaluation(rec) == []
    parsed = parse_evaluation_record(rec.to_manifest())
    assert parsed.evidence.swap_outcome.swap_verdict == swap_verdict


def test_human_critique_roundtrip_and_tamper_detection():
    manifest = EvaluationManifest(
        protocol_id="human-review-1",
        protocol_version="1",
        protocol_kind=ProtocolKind.HUMAN_CRITIQUE,
        subject=ArtifactRef(id="art-report-1", content_hash="sha256:rep1"),
        data_profile_ref="perc:sha256:prof2",
        required_attestation=AttestationLevel.SELF_ATTESTED,
        critique_spec=HumanCritiqueSpec(
            critique_id="crit-42",
            reviewer_actor_id="user-1",
            target_node_key="report",
            criterion="Domain expert verified reconciliation footnotes",
        ),
    )
    ev = EvaluationEvidence(
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        critique_outcome=HumanCritiqueOutcome(judgement=Verdict.PASS, rationale="Verified against audit extract"),
    )
    rec = judge_evaluation(manifest, ev)
    assert rec.verdict is Verdict.PASS
    assert verify_evaluation(rec) == []
    assert parse_evaluation_record(rec.to_manifest()) == rec

    rec.verdict = Verdict.FAIL
    assert verify_evaluation(rec) == ["verdict FAIL is not the rule's PASS"]
