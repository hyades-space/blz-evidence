"""Unit tests for Layer 2 proof attestation lattice and provenance primitives."""
from __future__ import annotations

import math
import pytest

from blazerops_evidence.proof import (
    ArtifactProvenance,
    AttestationLevel,
    Cost,
    NodeProofRef,
    NodeRuntimeFacts,
    attestation_satisfies,
    meet_attestation,
    parse_attestation_level,
    parse_cost,
    parse_node_proof,
    parse_node_runtime,
    parse_provenance,
)


def test_attestation_lattice_order_and_meet():
    assert attestation_satisfies(AttestationLevel.PLATFORM_ATTESTED, AttestationLevel.PLATFORM_ATTESTED)
    assert attestation_satisfies(AttestationLevel.PLATFORM_ATTESTED, AttestationLevel.SELF_ATTESTED)
    assert attestation_satisfies(AttestationLevel.SELF_ATTESTED, AttestationLevel.UNATTESTED)
    assert not attestation_satisfies(AttestationLevel.SELF_ATTESTED, AttestationLevel.PLATFORM_ATTESTED)
    assert not attestation_satisfies(AttestationLevel.UNATTESTED, AttestationLevel.SELF_ATTESTED)

    assert meet_attestation([]) is AttestationLevel.UNATTESTED
    assert meet_attestation([AttestationLevel.PLATFORM_ATTESTED]) is AttestationLevel.PLATFORM_ATTESTED
    assert meet_attestation([AttestationLevel.PLATFORM_ATTESTED, AttestationLevel.SELF_ATTESTED]) is AttestationLevel.SELF_ATTESTED
    assert meet_attestation([AttestationLevel.PLATFORM_ATTESTED, AttestationLevel.UNATTESTED]) is AttestationLevel.UNATTESTED


def test_parse_attestation_and_nonfinite_cost_rejected():
    assert parse_attestation_level(None) is AttestationLevel.UNATTESTED
    assert parse_attestation_level("platform_attested") is AttestationLevel.PLATFORM_ATTESTED
    with pytest.raises(ValueError, match="unknown attestation level"):
        parse_attestation_level("trusted")

    with pytest.raises(ValueError, match="non-finite"):
        Cost(unit="usd", quantity=math.nan).to_manifest()
    with pytest.raises(ValueError, match="non-finite"):
        parse_cost({"unit": "usd", "quantity": float("inf")})

    from blazerops_evidence.proof import parse_attestation_summary

    with pytest.raises(ValueError, match="all_inputs_sealed must be a bool"):
        parse_attestation_summary({"level": "platform_attested", "all_inputs_sealed": "false"})
    with pytest.raises(ValueError, match="all_inputs_sealed must be a bool"):
        parse_attestation_summary({"level": "platform_attested", "all_inputs_sealed": 1})


def test_node_proof_runtime_and_provenance_roundtrip():
    proof = NodeProofRef(
        attestation_level=AttestationLevel.PLATFORM_ATTESTED,
        consumed_input_digest="sha256:abc",
        proof_artifact_id="art-proof-1",
        proof_digest="sha256:def",
        ancestor_count=4,
    )
    assert parse_node_proof(proof.to_manifest()) == proof

    runtime = NodeRuntimeFacts(
        image_digest="sha256:img",
        resolved_model="claude-sonnet-4-6",
        compute_target_class="hyades_compute",
        wall_ms=1420,
        cost=Cost(unit="usd", quantity=0.04, status="measured"),
    )
    assert parse_node_runtime(runtime.to_manifest()) == runtime

    prov = ArtifactProvenance(
        module_id="hyades.geospatial",
        module_version="1.2.0",
        licence_id="lic-vendor-l1l2",
        source_kind="licensed_vendor",
    )
    assert parse_provenance(prov.to_manifest()) == prov
