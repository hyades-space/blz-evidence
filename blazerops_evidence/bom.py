"""Layer 2 — Run Bill of Materials (``RunBom``, ``BomNode``, ``BomArtifact``).

Records what ran, on what exact inputs, with what proof attestation, runtime
facts, and provenance — joining every artifact to Perception's ``D`` coordinate
via ``data_profile_ref``.

Wire compatibility:
- New documents write neutral ``schema_version = "1.0"``.
- ``parse_manifest`` accepts both ``schema_version`` and legacy ``csdp_version``
  forever, and accepts legacy ``frame_ref`` as a fallback for
  ``data_profile_ref`` so zero historical records need rewriting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from blazerops_evidence.proof import (
    ArtifactProvenance,
    AttestationLevel,
    AttestationSummary,
    NodeProofRef,
    NodeRuntimeFacts,
    meet_attestation,
    parse_attestation_summary,
    parse_node_proof,
    parse_node_runtime,
    parse_provenance,
)
from blazerops_evidence.types import UNSPECIFIED, ArtifactClass

SCHEMA_VERSION = "1.0"
LEGACY_CSDP_VERSION = "0.1"


@dataclass
class BomArtifact:
    """One produced artifact, content-addressed and optionally linked to Perception."""

    id: str
    name: str = ""
    kind: str = ""
    artifact_class: ArtifactClass | None = None
    uri: str = ""
    content_hash: str = ""
    size_bytes: int | None = None
    data_profile_ref: str = ""
    frame_ref: str = ""
    provenance: ArtifactProvenance | None = None
    annotations: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.data_profile_ref and self.frame_ref:
            self.data_profile_ref = self.frame_ref

    def to_manifest(self) -> dict:
        out: dict = {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "artifact_class": (
                self.artifact_class.name
                if self.artifact_class
                else "ARTIFACT_CLASS_UNSPECIFIED"
            ),
            "uri": self.uri,
            "content_hash": self.content_hash,
        }
        if self.size_bytes is not None:
            out["size_bytes"] = str(self.size_bytes)
        if self.data_profile_ref:
            out["data_profile_ref"] = self.data_profile_ref
        if self.frame_ref:
            out["frame_ref"] = self.frame_ref
        if self.provenance is not None:
            prov = self.provenance.to_manifest()
            if prov:
                out["provenance"] = prov
        out["annotations"] = dict(self.annotations)
        return out


@dataclass
class BomNode:
    """One pipeline node with lineage, proof reference, and runtime facts."""

    key: str
    op: str = ""
    status: str = ""
    component_hash: str = ""
    produced: list[BomArtifact] = field(default_factory=list)
    consumed_ids: list[str] = field(default_factory=list)
    proof: NodeProofRef | None = None
    runtime: NodeRuntimeFacts | None = None
    provenance: ArtifactProvenance | None = None
    annotations: dict[str, str] = field(default_factory=dict)
    executed: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.executed, bool):
            raise ValueError(f"executed must be a bool, got {self.executed!r}")

    def to_manifest(self) -> dict:
        out: dict = {
            "key": self.key,
            "op": self.op,
            "status": self.status,
            "component_hash": self.component_hash,
            "produced": [a.to_manifest() for a in self.produced],
            "consumed_ids": list(self.consumed_ids),
        }
        if self.executed is False:
            out["executed"] = False
        if self.proof is not None:
            out["proof"] = self.proof.to_manifest()
        if self.runtime is not None:
            rt = self.runtime.to_manifest()
            if rt:
                out["runtime"] = rt
        if self.provenance is not None:
            prov = self.provenance.to_manifest()
            if prov:
                out["provenance"] = prov
        out["annotations"] = dict(self.annotations)
        return out


@dataclass
class RunBom:
    """The bill of materials of one pipeline run (Layer 2 canonical document)."""

    run_id: str
    pipeline_id: str = ""
    project_id: str = ""
    status: str = ""
    nodes: list[BomNode] = field(default_factory=list)
    attestation: AttestationSummary | None = None
    schema_version: str = SCHEMA_VERSION

    def rollup(self) -> dict[str, int]:
        """Artifact count per class name (``unspecified`` for unclassified)."""
        counts: dict[str, int] = {}
        for node in self.nodes:
            for art in node.produced:
                key = art.artifact_class.value if art.artifact_class else UNSPECIFIED
                counts[key] = counts.get(key, 0) + 1
        return counts

    def effective_attestation(self) -> AttestationLevel:
        """Meet of node proof attestations (or explicit run-level summary if no node carries proof).

        Fail-closed on partial proofs: non-executing pointer nodes (``executed=False``
        with ``proof=None``) do not downgrade the run, while every executed node lacking
        ``proof`` contributes ``UNATTESTED`` and any node carrying a ``proof`` (even when
        ``executed=False``) participates in the meet so mixed runs never inflate to
        ``PLATFORM_ATTESTED``.
        """
        proof_bearers = [n for n in self.nodes if n.executed or n.proof is not None]
        if any(n.proof is not None for n in proof_bearers):
            node_levels = [
                n.proof.attestation_level if n.proof is not None else AttestationLevel.UNATTESTED
                for n in proof_bearers
            ]
            computed = meet_attestation(node_levels)
            if self.attestation is not None:
                return meet_attestation([computed, self.attestation.level])
            return computed
        if self.attestation is not None:
            return self.attestation.level
        return AttestationLevel.UNATTESTED

    def to_manifest(self) -> dict:
        out: dict = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "pipeline_id": self.pipeline_id,
        }
        if self.project_id:
            out["project_id"] = self.project_id
        out["status"] = self.status
        out["nodes"] = [n.to_manifest() for n in self.nodes]
        if self.attestation is not None:
            out["attestation"] = self.attestation.to_manifest()
        out["rollup"] = {k: str(v) for k, v in self.rollup().items()}
        return out


def parse_manifest(manifest: dict) -> RunBom:
    """Parse a canonical ``RunBom`` (accepting both ``schema_version`` and legacy ``csdp_version``)."""
    try:
        version = manifest.get("schema_version") or manifest.get("csdp_version") or SCHEMA_VERSION
        nodes = [_parse_node(n) for n in manifest["nodes"]]
        return RunBom(
            run_id=manifest["run_id"],
            pipeline_id=manifest.get("pipeline_id", ""),
            project_id=manifest.get("project_id", ""),
            status=manifest.get("status", ""),
            nodes=nodes,
            attestation=parse_attestation_summary(manifest.get("attestation")),
            schema_version=str(version),
        )
    except KeyError as exc:
        raise ValueError(f"BOM manifest missing required field: {exc}") from exc


def _parse_node(n: dict) -> BomNode:
    raw_executed = n.get("executed", True)
    if not isinstance(raw_executed, bool):
        raise ValueError(f"executed must be a bool, got {raw_executed!r}")
    return BomNode(
        key=n["key"],
        op=n.get("op", ""),
        status=n.get("status", ""),
        component_hash=n.get("component_hash", ""),
        produced=[_parse_artifact(a) for a in n.get("produced", [])],
        consumed_ids=list(n.get("consumed_ids", [])),
        proof=parse_node_proof(n.get("proof")),
        runtime=parse_node_runtime(n.get("runtime")),
        provenance=parse_provenance(n.get("provenance")),
        annotations=dict(n.get("annotations", {})),
        executed=raw_executed,
    )


def _parse_artifact(a: dict) -> BomArtifact:
    raw = a.get("artifact_class", "ARTIFACT_CLASS_UNSPECIFIED")
    if raw == "ARTIFACT_CLASS_UNSPECIFIED":
        klass = None
    else:
        try:
            klass = ArtifactClass[raw]
        except KeyError:
            raise ValueError(f"unknown artifact_class {raw!r}") from None
    frame_ref = a.get("frame_ref", "")
    data_profile_ref = a.get("data_profile_ref", "") or frame_ref
    return BomArtifact(
        id=a["id"],
        name=a.get("name", ""),
        kind=a.get("kind", ""),
        artifact_class=klass,
        uri=a.get("uri", ""),
        content_hash=a.get("content_hash", ""),
        size_bytes=int(a["size_bytes"]) if "size_bytes" in a and a["size_bytes"] is not None else None,
        data_profile_ref=data_profile_ref,
        frame_ref=frame_ref,
        provenance=parse_provenance(a.get("provenance")),
        annotations=dict(a.get("annotations", {})),
    )


__all__ = [
    "LEGACY_CSDP_VERSION",
    "SCHEMA_VERSION",
    "UNSPECIFIED",
    "ArtifactClass",
    "BomArtifact",
    "BomNode",
    "RunBom",
    "parse_manifest",
]
