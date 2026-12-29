"""Unit tests for Layer 3 generalized evaluation protocols (non-ML rules, swaps, critiques)."""
from __future__ import annotations

import pytest

from blz_evidence import (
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
from blz_evidence.evaluation import (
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


def test_evaluation_manifest_and_parser_fail_closed_invariants():
    from blz_evidence.evaluation import HUMAN_CRITIQUE_MISSING, RULE_CHECK_DUPLICATE

    # 1. statistical_comparison rejected in EvaluationManifest
    with pytest.raises(ValueError, match="AcceptanceManifest"):
        EvaluationManifest(
            protocol_id="stat-1",
            protocol_version="1",
            protocol_kind=ProtocolKind.STATISTICAL_COMPARISON,
            subject=ArtifactRef(id="a1"),
        )

    # 2. All-optional rule_checks rejected (no vacuous PASS)
    with pytest.raises(ValueError, match="at least one required=True"):
        EvaluationManifest(
            protocol_id="opt-only",
            protocol_version="1",
            protocol_kind=ProtocolKind.RULE_AND_INVARIANT,
            subject=ArtifactRef(id="a1"),
            rule_checks=[RuleCheckSpec(check_id="advisory", required=False)],
        )

    # 3. Duplicate check_id rejected in manifest
    with pytest.raises(ValueError, match="duplicate rule check_id"):
        EvaluationManifest(
            protocol_id="dup-manifest",
            protocol_version="1",
            protocol_kind=ProtocolKind.RULE_AND_INVARIANT,
            subject=ArtifactRef(id="a1"),
            rule_checks=[
                RuleCheckSpec(check_id="c1", required=True),
                RuleCheckSpec(check_id="c1", required=True),
            ],
        )

    # 4. Duplicate check_id in rule_outcomes fails closed (never last-write-wins)
    m_rule = EvaluationManifest(
        protocol_id="dup-outcomes",
        protocol_version="1",
        protocol_kind=ProtocolKind.RULE_AND_INVARIANT,
        subject=ArtifactRef(id="a1"),
        rule_checks=[RuleCheckSpec(check_id="c1", required=True, min_support=1)],
    )
    ev_dup = EvaluationEvidence(
        identities_match=True,
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        rule_outcomes=[
            RuleCheckOutcome(check_id="c1", passed=False, support_n=10),
            RuleCheckOutcome(check_id="c1", passed=True, support_n=10),
        ],
    )
    assert decide_evaluation(m_rule, ev_dup) == (Verdict.INSUFFICIENT_EVIDENCE, [RULE_CHECK_DUPLICATE])

    # 5. Missing human critique uses HUMAN_CRITIQUE_MISSING (not HUMAN_CRITIQUE_RECORDED)
    m_crit = EvaluationManifest(
        protocol_id="crit-missing",
        protocol_version="1",
        protocol_kind=ProtocolKind.HUMAN_CRITIQUE,
        subject=ArtifactRef(id="a1"),
        critique_spec=HumanCritiqueSpec(
            critique_id="c1", reviewer_actor_id="u1", target_node_key="n1", criterion="ok"
        ),
    )
    ev_no_crit = EvaluationEvidence(
        identities_match=True,
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        critique_outcome=None,
    )
    assert decide_evaluation(m_crit, ev_no_crit) == (Verdict.INSUFFICIENT_EVIDENCE, [HUMAN_CRITIQUE_MISSING])

    # 6. parse_evaluation_record fails closed on null/empty required_attestation, missing identities_match,
    #    and malformed swap_spec/critique_spec/swap_outcome
    rec = judge_evaluation(
        m_rule,
        EvaluationEvidence(
            identities_match=True,
            observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
            rule_outcomes=[RuleCheckOutcome(check_id="c1", passed=True, support_n=10)],
        ),
    )
    base_doc = rec.to_manifest()

    for bad_req in (None, "", "  "):
        doc = dict(base_doc, manifest=dict(base_doc["manifest"], required_attestation=bad_req))
        with pytest.raises(ValueError, match="required_attestation"):
            parse_evaluation_record(doc)

    doc_no_id = dict(base_doc, evidence={k: v for k, v in base_doc["evidence"].items() if k != "identities_match"})
    with pytest.raises(ValueError, match="missing required field"):
        parse_evaluation_record(doc_no_id)

    doc_str_id = dict(base_doc, evidence=dict(base_doc["evidence"], identities_match="false"))
    with pytest.raises(ValueError, match="identities_match must be a bool"):
        parse_evaluation_record(doc_str_id)

    doc_bad_swap = dict(
        base_doc,
        manifest=dict(
            base_doc["manifest"],
            protocol_kind="generalisation_swap",
            swap_spec={"kernel_id": "k1"},
        ),
    )
    with pytest.raises(ValueError, match="missing required field"):
        parse_evaluation_record(doc_bad_swap)


def test_reward_authority_gating_and_legacy_hash_preservation():
    from blz_evidence import (
        REWARD_AUTHORITY_INSUFFICIENT,
        RewardAuthority,
        evaluation_hash,
    )

    spec = GeneralisationSwapSpec(
        kernel_id="kern-1",
        baseline_version_id="v1",
        candidate_version_id="v2",
        target_pipeline_id="pipe-1",
        swap_node_key="score",
    )

    # 1. Omitting required_reward_authority omits key from manifest JSON (preserving legacy hashes)
    legacy_manifest = EvaluationManifest(
        protocol_id="swap-v1",
        protocol_version="1",
        protocol_kind=ProtocolKind.GENERALISATION_SWAP,
        subject=ArtifactRef(id="code-v2", content_hash="sha256:code2"),
        required_attestation=AttestationLevel.SELF_ATTESTED,
        swap_spec=spec,
    )
    assert "required_reward_authority" not in legacy_manifest.to_manifest()
    advisory_outcome = GeneralisationSwapOutcome(
        swap_verdict="better",
        detail="LLM judged output clearer",
        reward_authority=RewardAuthority.ADVISORY_LLM,
    )
    legacy_rec = judge_evaluation(
        legacy_manifest,
        EvaluationEvidence(
            observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
            swap_outcome=advisory_outcome,
        ),
    )
    assert legacy_rec.verdict is Verdict.PASS
    assert verify_evaluation(legacy_rec) == []
    parsed_legacy = parse_evaluation_record(legacy_rec.to_manifest())
    assert parsed_legacy == legacy_rec
    assert parsed_legacy.evidence.swap_outcome.reward_authority is RewardAuthority.ADVISORY_LLM

    # 2. Manifest requiring VERIFIED reward authority fails closed on ADVISORY_LLM and None
    strict_manifest = EvaluationManifest(
        protocol_id="swap-v1",
        protocol_version="1",
        protocol_kind=ProtocolKind.GENERALISATION_SWAP,
        subject=ArtifactRef(id="code-v2", content_hash="sha256:code2"),
        required_attestation=AttestationLevel.SELF_ATTESTED,
        required_reward_authority=RewardAuthority.VERIFIED,
        swap_spec=spec,
    )
    assert strict_manifest.to_manifest()["required_reward_authority"] == "verified"
    assert evaluation_hash(strict_manifest) != evaluation_hash(legacy_manifest)

    for weak_outcome in (
        advisory_outcome,
        GeneralisationSwapOutcome(swap_verdict="better", reward_authority=None),
        GeneralisationSwapOutcome(swap_verdict="better", reward_authority=RewardAuthority.HUMAN),
    ):
        rec_weak = judge_evaluation(
            strict_manifest,
            EvaluationEvidence(
                observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
                swap_outcome=weak_outcome,
            ),
        )
        assert rec_weak.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert rec_weak.reasons == [REWARD_AUTHORITY_INSUFFICIENT]
        assert verify_evaluation(rec_weak) == []
        assert parse_evaluation_record(rec_weak.to_manifest()) == rec_weak

    # 3. Verified swap outcome satisfies required_reward_authority=VERIFIED
    rec_verified = judge_evaluation(
        strict_manifest,
        EvaluationEvidence(
            observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
            swap_outcome=GeneralisationSwapOutcome(
                swap_verdict="same_outputs",
                reward_authority=RewardAuthority.VERIFIED,
            ),
        ),
    )
    assert rec_verified.verdict is Verdict.PASS
    assert rec_verified.reasons == [SWAP_VERDICT_PASSED]
    assert verify_evaluation(rec_verified) == []
    assert parse_evaluation_record(rec_verified.to_manifest()) == rec_verified

    # 4. Parser rejects explicit null/empty/padded/unknown reward_authority values
    base_doc = rec_verified.to_manifest()
    for bad in (None, "", "  ", " verified ", "llm_magic"):
        bad_manifest = dict(base_doc, manifest=dict(base_doc["manifest"], required_reward_authority=bad))
        with pytest.raises(ValueError, match="reward_authority"):
            parse_evaluation_record(bad_manifest)
        bad_outcome = dict(
            base_doc,
            evidence=dict(
                base_doc["evidence"],
                swap_outcome=dict(base_doc["evidence"]["swap_outcome"], reward_authority=bad),
            ),
        )
        with pytest.raises(ValueError, match="reward_authority"):
            parse_evaluation_record(bad_outcome)

    # 5. RewardAuthority gating across RULE_AND_INVARIANT (VERIFIED) and HUMAN_CRITIQUE (HUMAN)
    m_rule_strict = EvaluationManifest(
        protocol_id="rule-strict",
        protocol_version="1",
        protocol_kind=ProtocolKind.RULE_AND_INVARIANT,
        subject=ArtifactRef(id="art-1", content_hash="sha256:a1"),
        required_attestation=AttestationLevel.SELF_ATTESTED,
        required_reward_authority=RewardAuthority.VERIFIED,
        rule_checks=[RuleCheckSpec(check_id="c1", required=True, min_support=1)],
    )
    rec_rule = judge_evaluation(
        m_rule_strict,
        EvaluationEvidence(
            observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
            rule_outcomes=[RuleCheckOutcome(check_id="c1", passed=True, support_n=5)],
        ),
    )
    assert rec_rule.verdict is Verdict.PASS
    assert verify_evaluation(rec_rule) == []

    crit_spec = HumanCritiqueSpec(
        critique_id="crit-1", reviewer_actor_id="rev-1", target_node_key="report", criterion="ok"
    )
    crit_ev = EvaluationEvidence(
        observed_attestation=AttestationLevel.PLATFORM_ATTESTED,
        critique_outcome=HumanCritiqueOutcome(judgement=Verdict.PASS, rationale="looks right"),
    )
    m_crit_verified = EvaluationManifest(
        protocol_id="crit-verified",
        protocol_version="1",
        protocol_kind=ProtocolKind.HUMAN_CRITIQUE,
        subject=ArtifactRef(id="art-1", content_hash="sha256:a1"),
        required_attestation=AttestationLevel.SELF_ATTESTED,
        required_reward_authority=RewardAuthority.VERIFIED,
        critique_spec=crit_spec,
    )
    rec_crit_blocked = judge_evaluation(m_crit_verified, crit_ev)
    assert rec_crit_blocked.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert rec_crit_blocked.reasons == [REWARD_AUTHORITY_INSUFFICIENT]
    assert verify_evaluation(rec_crit_blocked) == []

    m_crit_human = EvaluationManifest(
        protocol_id="crit-human",
        protocol_version="1",
        protocol_kind=ProtocolKind.HUMAN_CRITIQUE,
        subject=ArtifactRef(id="art-1", content_hash="sha256:a1"),
        required_attestation=AttestationLevel.SELF_ATTESTED,
        required_reward_authority=RewardAuthority.HUMAN,
        critique_spec=crit_spec,
    )
    rec_crit_ok = judge_evaluation(m_crit_human, crit_ev)
    assert rec_crit_ok.verdict is Verdict.PASS
    assert verify_evaluation(rec_crit_ok) == []
