"""Unit tests for Layer 2 RunBom serialization and legacy CSDP 0.1 compatibility."""
from __future__ import annotations

import pytest

from blazerops_evidence import (
    ArtifactClass,
    ArtifactProvenance,
    AttestationLevel,
    AttestationSummary,
    BomArtifact,
    BomNode,
    Cost,
    NodeProofRef,
    NodeRuntimeFacts,
    RunBom,
    SCHEMA_VERSION,
    parse_manifest,
)


def test_run_bom_emits_neutral_schema_version_and_roundtrips():
    bom = RunBom(
        run_id="run-1",
        pipeline_id="wf-1",
        project_id="proj-1",
        status="succeeded",
        attestation=AttestationSummary(
            level=AttestationLevel.PLATFORM_ATTESTED,
            all_inputs_sealed=True,
        ),
        nodes=[
            BomNode(
                key="ingest",
                op="ingest_dataset",
                status="succeeded",
                component_hash="sha256:comp1",
                produced=[
                    BomArtifact(
                        id="art-1",
                        name="policies",
                        kind="table",
                        artifact_class=ArtifactClass.DATA,
                        uri="s3://bucket/policies.parquet",
                        content_hash="sha256:data1",
                        size_bytes=4096,
                        data_profile_ref="perc:sha256:prof1",
                        provenance=ArtifactProvenance(
                            module_id="hyades.tabular",
                            module_version="0.1.0",
                            licence_id="org-owned",
                        ),
                    )
                ],
                proof=NodeProofRef(
                    attestation_level=AttestationLevel.PLATFORM_ATTESTED,
                    consumed_input_digest="sha256:ci1",
                    ancestor_count=0,
                ),
                runtime=NodeRuntimeFacts(
                    image_digest="sha256:img1",
                    compute_target_class="hyades_compute",
                    wall_ms=850,
                    cost=Cost(unit="usd", quantity=0.01, status="measured"),
                ),
            ),
            BomNode(
                key="analyse",
                op="llm_analysis",
                status="succeeded",
                consumed_ids=["art-1"],
                produced=[
                    BomArtifact(
                        id="art-2",
                        name="remediation_summary",
                        kind="analytic",
                        artifact_class=ArtifactClass.ANALYTIC,
                        content_hash="sha256:out1",
                    )
                ],
                proof=NodeProofRef(
                    attestation_level=AttestationLevel.SELF_ATTESTED,
                    consumed_input_digest="sha256:ci2",
                    ancestor_count=1,
                ),
                runtime=NodeRuntimeFacts(resolved_model="gpt-5.2", wall_ms=2100),
            ),
        ],
    )

    doc = bom.to_manifest()
    assert doc["schema_version"] == SCHEMA_VERSION
    assert "csdp_version" not in doc
    assert doc["project_id"] == "proj-1"
    assert doc["rollup"] == {"data": "1", "analytic": "1"}
    assert bom.effective_attestation() is AttestationLevel.SELF_ATTESTED

    parsed = parse_manifest(doc)
    assert parsed == bom
    assert parsed.nodes[0].produced[0].data_profile_ref == "perc:sha256:prof1"
    assert parsed.nodes[1].runtime.resolved_model == "gpt-5.2"


def test_legacy_csdp_01_bom_parses_with_frame_ref_fallback():
    legacy = {
        "csdp_version": "0.1",
        "run_id": "run-legacy",
        "pipeline_id": "wf-legacy",
        "status": "succeeded",
        "nodes": [
            {
                "key": "cube",
                "op": "build_cube",
                "status": "succeeded",
                "component_hash": "sha256:c0",
                "produced": [
                    {
                        "id": "a0",
                        "name": "s2_cube",
                        "kind": "cube",
                        "artifact_class": "DATA",
                        "uri": "s3://b/c.npy",
                        "content_hash": "sha256:h0",
                        "size_bytes": "1024",
                        "frame_ref": "frame://s2/utm32n",
                        "annotations": {},
                    },
                    {
                        "id": "a1",
                        "name": "misc",
                        "kind": "custom",
                        "artifact_class": "ARTIFACT_CLASS_UNSPECIFIED",
                        "uri": "",
                        "content_hash": "",
                        "frame_ref": "",
                        "annotations": {},
                    },
                ],
                "consumed_ids": [],
                "annotations": {"network": "internet"},
            }
        ],
        "rollup": {"data": "1", "unspecified": "1"},
    }

    parsed = parse_manifest(legacy)
    assert parsed.schema_version == "0.1"
    assert parsed.effective_attestation() is AttestationLevel.UNATTESTED
    art0 = parsed.nodes[0].produced[0]
    assert art0.size_bytes == 1024
    assert art0.frame_ref == "frame://s2/utm32n"
    assert art0.data_profile_ref == "frame://s2/utm32n"
    assert parsed.nodes[0].produced[1].artifact_class is None
    assert parsed.rollup() == {"data": 1, "unspecified": 1}


def test_parse_manifest_rejects_malformed_or_unknown_class():
    with pytest.raises(ValueError, match="missing required field"):
        parse_manifest({"nodes": []})
    with pytest.raises(ValueError, match="unknown artifact_class"):
        parse_manifest({
            "run_id": "r1",
            "nodes": [{"key": "n1", "produced": [{"id": "a1", "artifact_class": "BOGUS"}]}],
        })


def test_mixed_attested_and_unproved_nodes_fail_closed_to_unattested():
    bom = RunBom(
        run_id="run-mixed",
        attestation=AttestationSummary(level=AttestationLevel.PLATFORM_ATTESTED, all_inputs_sealed=True),
        nodes=[
            BomNode(key="proved", proof=NodeProofRef(attestation_level=AttestationLevel.PLATFORM_ATTESTED)),
            BomNode(key="unproved", proof=None),
        ],
    )
    assert bom.effective_attestation() is AttestationLevel.UNATTESTED


def test_non_executing_pointer_node_preserves_platform_attested_effective_attestation():
    bom = RunBom(
        run_id="run-passthrough",
        attestation=AttestationSummary(
            level=AttestationLevel.PLATFORM_ATTESTED,
            all_inputs_sealed=True,
        ),
        nodes=[
            BomNode(
                key="ingest",
                op="ingest_dataset",
                status="succeeded",
                executed=False,
                proof=None,
                produced=[
                    BomArtifact(
                        id="art-1",
                        name="raw_inputs",
                        kind="table",
                        artifact_class=ArtifactClass.DATA,
                    )
                ],
            ),
            BomNode(
                key="compute",
                op="map_step",
                status="succeeded",
                consumed_ids=["art-1"],
                proof=NodeProofRef(
                    attestation_level=AttestationLevel.PLATFORM_ATTESTED,
                    consumed_input_digest="sha256:ci1",
                    ancestor_count=1,
                ),
            ),
        ],
    )
    assert bom.effective_attestation() is AttestationLevel.PLATFORM_ATTESTED

    bom_without_summary = RunBom(
        run_id="run-passthrough-no-summary",
        nodes=bom.nodes,
    )
    assert bom_without_summary.effective_attestation() is AttestationLevel.PLATFORM_ATTESTED

    bom_lower_summary = RunBom(
        run_id="run-passthrough-lower-summary",
        attestation=AttestationSummary(level=AttestationLevel.SELF_ATTESTED),
        nodes=bom.nodes,
    )
    assert bom_lower_summary.effective_attestation() is AttestationLevel.SELF_ATTESTED


def test_executed_node_missing_proof_still_fails_closed_unattested():
    unproved = BomNode(key="unproved", op="reduce_step", proof=None)
    assert unproved.executed is True
    bom = RunBom(
        run_id="run-missing-exec-proof",
        attestation=AttestationSummary(
            level=AttestationLevel.PLATFORM_ATTESTED,
            all_inputs_sealed=True,
        ),
        nodes=[
            BomNode(key="ingest", op="ingest_dataset", executed=False, proof=None),
            BomNode(
                key="proved",
                op="map_step",
                executed=True,
                proof=NodeProofRef(attestation_level=AttestationLevel.PLATFORM_ATTESTED),
            ),
            unproved,
        ],
    )
    assert bom.effective_attestation() is AttestationLevel.UNATTESTED


def test_non_executing_node_carrying_proof_still_participates_in_meet():
    bom_self = RunBom(
        run_id="run-non-exec-self-proof",
        attestation=AttestationSummary(
            level=AttestationLevel.PLATFORM_ATTESTED,
            all_inputs_sealed=True,
        ),
        nodes=[
            BomNode(
                key="pointer_with_proof",
                executed=False,
                proof=NodeProofRef(attestation_level=AttestationLevel.SELF_ATTESTED),
            ),
            BomNode(
                key="compute",
                executed=True,
                proof=NodeProofRef(attestation_level=AttestationLevel.PLATFORM_ATTESTED),
            ),
        ],
    )
    assert bom_self.effective_attestation() is AttestationLevel.SELF_ATTESTED

    bom_unattested = RunBom(
        run_id="run-non-exec-unattested-proof",
        attestation=AttestationSummary(
            level=AttestationLevel.PLATFORM_ATTESTED,
            all_inputs_sealed=True,
        ),
        nodes=[
            BomNode(
                key="pointer_with_unattested",
                executed=False,
                proof=NodeProofRef(attestation_level=AttestationLevel.UNATTESTED),
            ),
            BomNode(
                key="compute",
                executed=True,
                proof=NodeProofRef(attestation_level=AttestationLevel.PLATFORM_ATTESTED),
            ),
        ],
    )
    assert bom_unattested.effective_attestation() is AttestationLevel.UNATTESTED


def test_all_non_executing_nodes_with_no_proofs_returns_unattested():
    nodes = [
        BomNode(key="ingest_a", op="ingest_dataset", executed=False, proof=None),
        BomNode(key="ingest_b", op="ingest_dataset", executed=False, proof=None),
    ]
    bom = RunBom(run_id="run-all-pointers", nodes=nodes)
    assert bom.effective_attestation() is AttestationLevel.UNATTESTED

    bom_explicit_summary = RunBom(
        run_id="run-all-pointers-summary",
        attestation=AttestationSummary(level=AttestationLevel.SELF_ATTESTED),
        nodes=nodes,
    )
    assert bom_explicit_summary.effective_attestation() is AttestationLevel.SELF_ATTESTED


def test_parse_manifest_executed_roundtrip_and_non_bool_rejection():
    bom = RunBom(
        run_id="run-rt",
        pipeline_id="wf-rt",
        status="succeeded",
        nodes=[
            BomNode(key="pointer", op="ingest_dataset", executed=False),
            BomNode(key="compute", op="map_step", executed=True),
            BomNode(key="default_exec", op="reduce_step"),
        ],
    )
    doc = bom.to_manifest()
    assert doc["nodes"][0]["executed"] is False
    assert "executed" not in doc["nodes"][1]
    assert "executed" not in doc["nodes"][2]

    parsed = parse_manifest(doc)
    assert parsed == bom
    assert parsed.nodes[0].executed is False
    assert parsed.nodes[1].executed is True
    assert parsed.nodes[2].executed is True

    explicit_true = parse_manifest(
        {"run_id": "run-explicit-true", "nodes": [{"key": "n1", "executed": True}]}
    )
    assert explicit_true.nodes[0].executed is True

    for bad_executed in ("false", "true", "", 0, 1, None, [], {}):
        with pytest.raises(ValueError, match="executed"):
            parse_manifest({"run_id": "run-bad", "nodes": [{"key": "n1", "executed": bad_executed}]})
        with pytest.raises(ValueError, match="executed"):
            BomNode(key="n1", executed=bad_executed)  # type: ignore[arg-type]
