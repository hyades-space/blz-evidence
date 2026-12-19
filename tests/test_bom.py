"""Unit tests for Layer 2 RunBom serialization and legacy CSDP 0.1 compatibility."""
from __future__ import annotations

import pytest

from hyades_evidence import (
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
