"""Layer 2 — Execution & custody proof attestation lattice and provenance primitives.

Aligns with the ``consumed-input.v1`` custody scheme:
- ``platform_attested > self_attested > unattested``
- ``meet_attestation`` computes the greatest lower bound (weakest link) across
  any set of inputs or nodes.
- ``ArtifactProvenance`` carries ``module_id``, ``module_version``,
  ``licence_id``, and ``source_kind`` so vendor licence revocation can purge
  vendor bytes while retaining org evidence and tombstones by construction.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
import math


class AttestationLevel(str, Enum):
    """Canonical attestation lattice (strongest to weakest)."""

    PLATFORM_ATTESTED = "platform_attested"
    SELF_ATTESTED = "self_attested"
    UNATTESTED = "unattested"

    def __str__(self) -> str:
        return self.value


_RANK: dict[AttestationLevel, int] = {
    AttestationLevel.UNATTESTED: 0,
    AttestationLevel.SELF_ATTESTED: 1,
    AttestationLevel.PLATFORM_ATTESTED: 2,
}


def parse_attestation_level(raw: str | AttestationLevel | None) -> AttestationLevel:
    """Parse an attestation level string; raises ValueError on unknown values."""
    if raw is None or raw == "":
        return AttestationLevel.UNATTESTED
    if isinstance(raw, AttestationLevel):
        return raw
    try:
        return AttestationLevel(raw)
    except ValueError:
        raise ValueError(f"unknown attestation level {raw!r}") from None


def attestation_satisfies(
    observed: AttestationLevel, required: AttestationLevel
) -> bool:
    """True iff ``observed`` is at least as strong as ``required``."""
    return _RANK[observed] >= _RANK[required]


def meet_attestation(levels: Iterable[AttestationLevel]) -> AttestationLevel:
    """Greatest lower bound (weakest link) over ``levels``.

    Empty input returns ``UNATTESTED`` (fail-closed: zero observations never
    manufacture platform attestation).
    """
    items = list(levels)
    if not items:
        return AttestationLevel.UNATTESTED
    return min(items, key=lambda lvl: _RANK[lvl])


@dataclass(frozen=True)
class Cost:
    """Measured compute or API cost (matches proto ``Cost``)."""

    unit: str = ""
    quantity: float = 0.0
    status: str = ""

    def to_manifest(self) -> dict:
        qty = float(self.quantity)
        if not math.isfinite(qty):
            raise ValueError(f"non-finite cost quantity {qty!r}")
        return {"unit": self.unit, "quantity": qty, "status": self.status}


def parse_cost(doc: dict | None) -> Cost | None:
    if doc is None:
        return None
    qty = float(doc.get("quantity", 0.0))
    if not math.isfinite(qty):
        raise ValueError(f"non-finite cost quantity {qty!r}")
    return Cost(unit=doc.get("unit", ""), quantity=qty, status=doc.get("status", ""))


@dataclass(frozen=True)
class ArtifactProvenance:
    """Module and licence provenance for hard-delete and licence-revocation custody."""

    module_id: str = ""
    module_version: str = ""
    licence_id: str = ""
    source_kind: str = ""

    def to_manifest(self) -> dict:
        out: dict[str, str] = {}
        if self.module_id:
            out["module_id"] = self.module_id
        if self.module_version:
            out["module_version"] = self.module_version
        if self.licence_id:
            out["licence_id"] = self.licence_id
        if self.source_kind:
            out["source_kind"] = self.source_kind
        return out


def parse_provenance(doc: dict | None) -> ArtifactProvenance | None:
    if not doc:
        return None
    return ArtifactProvenance(
        module_id=str(doc.get("module_id", "")),
        module_version=str(doc.get("module_version", "")),
        licence_id=str(doc.get("licence_id", "")),
        source_kind=str(doc.get("source_kind", "")),
    )


@dataclass(frozen=True)
class NodeProofRef:
    """Link from a ``BomNode`` to its ``consumed-input.v1`` seal and kernel proof."""

    attestation_level: AttestationLevel = AttestationLevel.UNATTESTED
    consumed_input_digest: str = ""
    proof_artifact_id: str = ""
    proof_digest: str = ""
    ancestor_count: int | None = None

    def to_manifest(self) -> dict:
        out: dict = {"attestation_level": self.attestation_level.value}
        if self.consumed_input_digest:
            out["consumed_input_digest"] = self.consumed_input_digest
        if self.proof_artifact_id:
            out["proof_artifact_id"] = self.proof_artifact_id
        if self.proof_digest:
            out["proof_digest"] = self.proof_digest
        if self.ancestor_count is not None:
            out["ancestor_count"] = str(self.ancestor_count)
        return out


def parse_node_proof(doc: dict | None) -> NodeProofRef | None:
    if doc is None:
        return None
    anc = doc.get("ancestor_count")
    return NodeProofRef(
        attestation_level=parse_attestation_level(doc.get("attestation_level")),
        consumed_input_digest=str(doc.get("consumed_input_digest", "")),
        proof_artifact_id=str(doc.get("proof_artifact_id", "")),
        proof_digest=str(doc.get("proof_digest", "")),
        ancestor_count=int(anc) if anc is not None else None,
    )


@dataclass(frozen=True)
class NodeRuntimeFacts:
    """Operational runtime facts for a ``BomNode`` (provider-neutral)."""

    image_digest: str = ""
    resolved_model: str = ""
    compute_target_class: str = ""
    wall_ms: int | None = None
    cost: Cost | None = None

    def to_manifest(self) -> dict:
        out: dict = {}
        if self.image_digest:
            out["image_digest"] = self.image_digest
        if self.resolved_model:
            out["resolved_model"] = self.resolved_model
        if self.compute_target_class:
            out["compute_target_class"] = self.compute_target_class
        if self.wall_ms is not None:
            out["wall_ms"] = str(self.wall_ms)
        if self.cost is not None:
            out["cost"] = self.cost.to_manifest()
        return out


def parse_node_runtime(doc: dict | None) -> NodeRuntimeFacts | None:
    if not doc:
        return None
    wall = doc.get("wall_ms")
    return NodeRuntimeFacts(
        image_digest=str(doc.get("image_digest", "")),
        resolved_model=str(doc.get("resolved_model", "")),
        compute_target_class=str(doc.get("compute_target_class", "")),
        wall_ms=int(wall) if wall is not None else None,
        cost=parse_cost(doc.get("cost")),
    )


@dataclass(frozen=True)
class AttestationSummary:
    """Run-level summary of execution & consumed-input custody attestation."""

    level: AttestationLevel = AttestationLevel.UNATTESTED
    consumed_input_protocol: str = "consumed-input.v1"
    all_inputs_sealed: bool = False

    def to_manifest(self) -> dict:
        return {
            "level": self.level.value,
            "consumed_input_protocol": self.consumed_input_protocol,
            "all_inputs_sealed": self.all_inputs_sealed,
        }


def parse_attestation_summary(doc: dict | None) -> AttestationSummary | None:
    if doc is None:
        return None
    raw_sealed = doc.get("all_inputs_sealed")
    if raw_sealed is None:
        sealed = False
    elif isinstance(raw_sealed, bool):
        sealed = raw_sealed
    else:
        raise ValueError(f"all_inputs_sealed must be a bool, got {raw_sealed!r}")
    return AttestationSummary(
        level=parse_attestation_level(doc.get("level")),
        consumed_input_protocol=str(doc.get("consumed_input_protocol", "consumed-input.v1")),
        all_inputs_sealed=sealed,
    )


__all__ = [
    "ArtifactProvenance",
    "AttestationLevel",
    "AttestationSummary",
    "Cost",
    "NodeProofRef",
    "NodeRuntimeFacts",
    "attestation_satisfies",
    "meet_attestation",
    "parse_attestation_level",
    "parse_attestation_summary",
    "parse_cost",
    "parse_node_proof",
    "parse_node_runtime",
    "parse_provenance",
]
