"""Reference example: verifiable geospatial pipeline (e.g. GeoNeMo / STAC / Rasterio)
wrapped in all three layers of ``blazerops-evidence``.

Run locally with:
    python examples/geospatial_verifiable_pipeline.py
"""
from __future__ import annotations

import json
import random

import blazerops_evidence as ev
from blazerops_evidence.modules.geospatial import (
    check_spatial_disjointness,
    check_temporal_disjointness,
    register_geospatial_module,
)


def register_geonemo_pack_extensions(contracts: ev.ContractRegistry) -> None:
    """Example of how an external geospatial pack (e.g. GeoNeMo Sentinel + Clay encoder)
    registers domain checks without modifying blazerops-evidence core."""

    def _check_embedding_dim(producer, consumer):
        if producer != consumer:
            return [f"embedding_dim: producer emits {producer}-d, consumer expects {consumer}-d"]
        return []

    contracts.register_dimension("geonemo.embedding_dim", _check_embedding_dim, module="geonemo.clay")


def main() -> None:
    # --- Layer 1: Plan-time edge contracts (geospatial + pack extension) ---
    types = ev.core_type_registry()
    contracts = ev.core_contract_registry()
    register_geospatial_module(types, contracts)
    register_geonemo_pack_extensions(contracts)

    bad_producer = ev.Contract({
        "geo.crs": "EPSG:4326",
        "geo.bands": ["B04", "B08", "B11"],
        "geo.resolution_m": 20,
        "geonemo.embedding_dim": 768,
    })
    expected_consumer = ev.Contract({
        "geo.crs": "EPSG:32610",
        "geo.bands": ["B08", "B04", "B11"],
        "geo.resolution_m": 10,
        "geonemo.embedding_dim": 1024,
    })
    mismatches = contracts.conflicts(bad_producer, expected_consumer)
    print("Layer 1 plan-time mismatches caught before compute:", mismatches)
    assert len(mismatches) == 4

    # --- Layer 2: Execution & custody RunBom (self-attested local run) ---
    bom = ev.RunBom(
        run_id="geo-run-2026-001",
        pipeline_id="sentinel2-change-detection",
        status="succeeded",
        attestation=ev.AttestationSummary(level=ev.AttestationLevel.SELF_ATTESTED, all_inputs_sealed=True),
        nodes=[
            ev.BomNode(
                key="stac_catalog_pointer",
                op="ingest_dataset",
                status="succeeded",
                executed=False,  # passthrough pointer node
                produced=[ev.BomArtifact(id="s2-raw", artifact_class=ev.ArtifactClass.DATA, content_hash="sha256:raw1")],
            ),
            ev.BomNode(
                key="chip_and_embed",
                op="geonemo.clay_embed",
                status="succeeded",
                consumed_ids=["s2-raw"],
                produced=[ev.BomArtifact(
                    id="s2-embeddings",
                    artifact_class=ev.ArtifactClass.DATA,
                    content_hash="sha256:emb1",
                    data_profile_ref="perc:sha256:s2-profile-01",
                )],
                proof=ev.NodeProofRef(
                    attestation_level=ev.AttestationLevel.SELF_ATTESTED,
                    consumed_input_digest="a" * 64,
                ),
            ),
            ev.BomNode(
                key="train_classifier",
                op="run_code",
                status="succeeded",
                consumed_ids=["s2-embeddings"],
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

    # --- Layer 3a: Spatial + temporal split independence guard (rule_and_invariant) ---
    train_cells = [f"h3:852834{i:02x}" for i in range(40)]
    test_cells = [f"h3:852835{i:02x}" for i in range(20)]
    split_manifest = ev.EvaluationManifest(
        protocol_id="s2-spatial-temporal-guard",
        protocol_version="1",
        protocol_kind=ev.ProtocolKind.RULE_AND_INVARIANT,
        subject=ev.ArtifactRef(id="model-candidate", content_hash="sha256:cand1"),
        bom_ref=ev.BomRef(run_id=bom.run_id),
        data_profile_ref="perc:sha256:s2-profile-01",
        required_attestation=ev.AttestationLevel.SELF_ATTESTED,
        rule_checks=[
            ev.RuleCheckSpec(check_id="geo.spatial_disjointness", kind="invariant", min_support=10),
            ev.RuleCheckSpec(check_id="geo.temporal_disjointness", kind="invariant", min_support=10),
        ],
    )
    split_record = ev.judge_evaluation(
        split_manifest,
        ev.EvaluationEvidence(
            identities_match=True,
            observed_attestation=parsed_bom.effective_attestation(),
            rule_outcomes=[
                check_spatial_disjointness(train_cells, test_cells),
                check_temporal_disjointness(
                    ["2025-06-01T10:00:00Z", "2025-11-30T10:00:00Z"],
                    [f"2026-01-{d:02d}T10:00:00Z" for d in range(1, 21)],
                    min_gap_seconds=86400 * 7,
                ),
            ],
        ),
    )
    assert split_record.verdict is ev.Verdict.PASS
    assert ev.verify_evaluation(split_record) == []
    print("Layer 3a spatial/temporal split guard:", split_record.verdict.value, split_record.reasons)

    # --- Layer 3b: Paired-bootstrap statistical acceptance on held-out tiles ---
    acc_manifest = ev.AcceptanceManifest(
        protocol_id="s2-change-iou",
        protocol_version="1",
        candidate=ev.Subject(
            artifact=ev.ArtifactRef(id="model-candidate", content_hash="sha256:cand1"),
            producer=ev.Producer(run_id=bom.run_id, node_key="train_classifier"),
        ),
        baseline=ev.Subject(artifact=ev.ArtifactRef(id="model-baseline", content_hash="sha256:base1")),
        evaluator=ev.Evaluator(kernel="eval-iou", kernel_version="1", image_digest="sha256:evalimg"),
        test_set=ev.TestSet(artifact_id="s2-holdout-2026", content_hash="sha256:holdout1"),
        metric=ev.Metric(name="iou", higher_better=True),
        decision=ev.DecisionRule(min_support=50, absolute_limit=0.70, relative_margin=0.0, confidence=0.95),
        uncertainty=ev.Uncertainty(resamples=2000),
        bom_ref=ev.BomRef(run_id=bom.run_id),
        data_profile_ref="perc:sha256:s2-profile-01",
        required_attestation=ev.AttestationLevel.SELF_ATTESTED,
    )
    rng = random.Random(42)
    base_iou = [0.68 + rng.uniform(-0.08, 0.08) for _ in range(120)]
    cand_iou = [b + 0.09 + rng.uniform(-0.03, 0.03) for b in base_iou]
    eh = ev.evidence_hash(acc_manifest)
    stats = ev.paired_bootstrap(
        cand_iou, base_iou,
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
                ev.HiddenFrom(node_key="train_classifier", run_id=bom.run_id, executions=["exec-1"])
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
        "baseline_iou": round(stats.baseline.mean, 4),
        "candidate_iou": round(stats.candidate.mean, 4),
        "diff_bounds": [round(stats.difference.lower, 4), round(stats.difference.mean, 4), round(stats.difference.upper, 4)],
    }))


if __name__ == "__main__":
    main()
