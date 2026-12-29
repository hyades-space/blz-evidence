"""Reference example: domain-neutral verifiable tabular ML pipeline
wrapped in all three layers of ``blazerops-evidence``.

Run locally with:
    python examples/tabular_verifiable_pipeline.py
"""
from __future__ import annotations

import json
import random

import blazerops_evidence as ev
from blazerops_evidence.modules.tabular import register_tabular_module


def register_custom_risk_extension(contracts: ev.ContractRegistry) -> None:
    """Example of how any team registers its own namespaced contract check
    without modifying blazerops-evidence core."""

    def _check_horizon_days(producer, consumer):
        if producer != consumer:
            return [
                f"risk.horizon_days: producer labels {producer}-day window, "
                f"consumer expects {consumer}-day window"
            ]
        return []

    contracts.register_dimension(
        "risk.horizon_days", _check_horizon_days, module="custom.risk"
    )


def check_entity_disjointness(
    train_entities: list[str], test_entities: list[str], *, check_id: str = "split.customer_disjoint"
) -> ev.RuleCheckOutcome:
    """Verify no entity ID appears in both train and holdout splits."""
    overlap = sorted(set(train_entities) & set(test_entities))
    return ev.RuleCheckOutcome(
        check_id=check_id,
        passed=len(overlap) == 0,
        support_n=len(test_entities),
        detail=f"{len(overlap)} overlapping entities between train and holdout",
    )


def main() -> None:
    # --- Layer 1: Plan-time edge contracts (tabular + custom extension) ---
    types = ev.core_type_registry()
    contracts = ev.core_contract_registry()
    register_tabular_module(types, contracts)
    register_custom_risk_extension(contracts)

    bad_producer = ev.Contract({
        "tabular.grain": "order_line",
        "tabular.currency": "NZD",
        "tabular.columns": {"customer_id": "string", "amount": "float64"},
        "risk.horizon_days": 30,
    })
    expected_consumer = ev.Contract({
        "tabular.grain": "order",
        "tabular.currency": "USD",
        "tabular.columns": {"customer_id": "string", "amount": "float64", "event_ts": "timestamp"},
        "risk.horizon_days": 90,
    })
    mismatches = contracts.conflicts(bad_producer, expected_consumer)
    print("Layer 1 plan-time mismatches caught before compute:", mismatches)
    assert len(mismatches) == 4

    # --- Layer 2: Execution & custody RunBom (self-attested local run) ---
    bom = ev.RunBom(
        run_id="tab-run-2026-001",
        pipeline_id="customer-retention-scoring",
        status="succeeded",
        attestation=ev.AttestationSummary(level=ev.AttestationLevel.SELF_ATTESTED, all_inputs_sealed=True),
        nodes=[
            ev.BomNode(
                key="warehouse_snapshot_pointer",
                op="ingest_dataset",
                status="succeeded",
                executed=False,  # passthrough pointer node
                produced=[ev.BomArtifact(id="orders-raw", artifact_class=ev.ArtifactClass.DATA, content_hash="sha256:raw1")],
            ),
            ev.BomNode(
                key="build_features",
                op="run_code",
                status="succeeded",
                consumed_ids=["orders-raw"],
                produced=[ev.BomArtifact(
                    id="customer-features",
                    artifact_class=ev.ArtifactClass.DATA,
                    content_hash="sha256:feat1",
                    data_profile_ref="perc:sha256:orders-profile-01",
                )],
                proof=ev.NodeProofRef(
                    attestation_level=ev.AttestationLevel.SELF_ATTESTED,
                    consumed_input_digest="a" * 64,
                ),
            ),
            ev.BomNode(
                key="train_model",
                op="run_code",
                status="succeeded",
                consumed_ids=["customer-features"],
                produced=[ev.BomArtifact(
                    id="model-candidate",
                    artifact_class=ev.ArtifactClass.WEIGHTS,
                    content_hash="sha256:cand1",
                )],
                proof=ev.NodeProofRef(
                    attestation_level=ev.AttestationLevel.SELF_ATTESTED,
                    consumed_input_digest="b" * 64,
                ),
            ),
        ],
    )
    parsed_bom = ev.parse_manifest(bom.to_manifest())
    print("Layer 2 RunBom schema_version:", bom.to_manifest()["schema_version"],
          "effective_attestation:", parsed_bom.effective_attestation().value)
    assert parsed_bom.effective_attestation() is ev.AttestationLevel.SELF_ATTESTED

    # --- Layer 3a: Entity-disjoint holdout guard (rule_and_invariant) ---
    train_customers = [f"cust-{i:04d}" for i in range(1, 801)]
    test_customers = [f"cust-{i:04d}" for i in range(801, 1001)]
    split_manifest = ev.EvaluationManifest(
        protocol_id="holdout-entity-guard",
        protocol_version="1",
        protocol_kind=ev.ProtocolKind.RULE_AND_INVARIANT,
        subject=ev.ArtifactRef(id="model-candidate", content_hash="sha256:cand1"),
        bom_ref=ev.BomRef(run_id=bom.run_id),
        data_profile_ref="perc:sha256:orders-profile-01",
        required_attestation=ev.AttestationLevel.SELF_ATTESTED,
        rule_checks=[
            ev.RuleCheckSpec(check_id="split.customer_disjoint", kind="invariant", min_support=100),
        ],
    )
    split_record = ev.judge_evaluation(
        split_manifest,
        ev.EvaluationEvidence(
            identities_match=True,
            observed_attestation=parsed_bom.effective_attestation(),
            rule_outcomes=[
                check_entity_disjointness(train_customers, test_customers),
            ],
        ),
    )
    assert split_record.verdict is ev.Verdict.PASS
    assert ev.verify_evaluation(split_record) == []
    print("Layer 3a entity-disjoint split guard:", split_record.verdict.value, split_record.reasons)

    # --- Layer 3b: Paired-bootstrap statistical acceptance on held-out accounts ---
    acc_manifest = ev.AcceptanceManifest(
        protocol_id="retention-pr-auc",
        protocol_version="1",
        candidate=ev.Subject(
            artifact=ev.ArtifactRef(id="model-candidate", content_hash="sha256:cand1"),
            producer=ev.Producer(run_id=bom.run_id, node_key="train_model"),
        ),
        baseline=ev.Subject(artifact=ev.ArtifactRef(id="model-baseline", content_hash="sha256:base1")),
        evaluator=ev.Evaluator(kernel="eval-pr-auc", kernel_version="1", image_digest="sha256:evalimg"),
        test_set=ev.TestSet(artifact_id="orders-holdout-2026", content_hash="sha256:holdout1"),
        metric=ev.Metric(name="pr_auc", higher_better=True),
        decision=ev.DecisionRule(min_support=100, absolute_limit=0.70, relative_margin=0.0, confidence=0.95),
        uncertainty=ev.Uncertainty(resamples=2000),
        bom_ref=ev.BomRef(run_id=bom.run_id),
        data_profile_ref="perc:sha256:orders-profile-01",
        required_attestation=ev.AttestationLevel.SELF_ATTESTED,
    )
    rng = random.Random(42)
    base_scores = [0.69 + rng.uniform(-0.07, 0.07) for _ in range(200)]
    cand_scores = [b + 0.08 + rng.uniform(-0.03, 0.03) for b in base_scores]
    eh = ev.evidence_hash(acc_manifest)
    stats = ev.paired_bootstrap(
        cand_scores, base_scores,
        resamples=acc_manifest.uncertainty.resamples,
        level=ev.bound_level(acc_manifest.decision.confidence),
        seed=ev.seed_from(eh),
    )
    acc_record = ev.judge(
        acc_manifest,
        ev.Evidence(
            identities_match=True,
            observed_attestation=parsed_bom.effective_attestation(),
            isolation=ev.Isolation(hidden_from=[
                ev.HiddenFrom(node_key="train_model", run_id=bom.run_id, executions=["exec-1"])
            ]),
        ),
        stats,
        limitations=[ev.DEFAULT_ISOLATION_LIMITATION],
    )
    assert acc_record.verdict is ev.Verdict.PASS
    assert ev.verify(acc_record, required_limitation=ev.DEFAULT_ISOLATION_LIMITATION) == []
    print("Layer 3b statistical acceptance:", json.dumps({
        "verdict": acc_record.verdict.value,
        "evidence_hash": acc_record.evidence_hash[:24] + "...",
        "baseline_pr_auc": round(stats.baseline.mean, 4),
        "candidate_pr_auc": round(stats.candidate.mean, 4),
        "diff_bounds": [round(stats.difference.lower, 4), round(stats.difference.mean, 4), round(stats.difference.upper, 4)],
    }))


if __name__ == "__main__":
    main()
