"""The BlazerOps evidence protocol (``hyades-evidence``).

Pure Python with zero runtime dependencies (optional ``[bootstrap]`` extra for
vectorised ``paired_bootstrap``). Three composable layers:

- Layer 1 (``types``, ``contract``, ``modules``): domain-neutral vocabulary and
  module-extensible edge contract registries.
- Layer 2 (``proof``, ``bom``): execution and custody bill of materials.
- Layer 3 (``acceptance``, ``evaluation``): generalized evaluation and
  acceptance records.
"""
from __future__ import annotations

from hyades_evidence.acceptance import (
    ATTESTATION_INSUFFICIENT,
    AcceptanceManifest,
    AcceptanceRecord,
    ArtifactRef,
    Attempt,
    BomRef,
    Bounds,
    DecisionRule,
    Evaluator,
    Evidence,
    HiddenFrom,
    Isolation,
    Metric,
    Producer,
    RetryPolicy,
    Statistics,
    Subject,
    TestSet,
    TestSetProducer,
    Uncertainty,
    Verdict,
    bound_level,
    canonical_bytes,
    decide,
    evidence_hash,
    judge,
    paired_bootstrap,
    parse_acceptance_manifest,
    parse_record,
    seed_from,
    verify,
)
from hyades_evidence.bom import (
    LEGACY_CSDP_VERSION,
    BomArtifact,
    BomNode,
    RunBom,
    parse_manifest,
)
from hyades_evidence.contract import Contract, ContractRegistry, core_contract_registry
from hyades_evidence.evaluation import (
    EvaluationEvidence,
    EvaluationManifest,
    EvaluationRecord,
    GeneralisationSwapOutcome,
    GeneralisationSwapSpec,
    HumanCritiqueOutcome,
    HumanCritiqueSpec,
    ProtocolKind,
    RuleCheckOutcome,
    RuleCheckSpec,
    decide_evaluation,
    evaluation_hash,
    judge_evaluation,
    parse_evaluation_record,
    verify_evaluation,
)
from hyades_evidence.proof import (
    ArtifactProvenance,
    AttestationLevel,
    AttestationSummary,
    Cost,
    NodeProofRef,
    NodeRuntimeFacts,
    attestation_satisfies,
    meet_attestation,
)
from hyades_evidence.types import (
    CORE_ARTIFACT_TYPES,
    UNSPECIFIED,
    ArtifactClass,
    Coercion,
    TypeRegistry,
    core_type_registry,
)

__version__ = "0.1.0"
SCHEMA_VERSION = "1.0"

__all__ = [
    "CORE_ARTIFACT_TYPES",
    "LEGACY_CSDP_VERSION",
    "SCHEMA_VERSION",
    "UNSPECIFIED",
    "ArtifactClass",
    "ArtifactProvenance",
    "AttestationLevel",
    "AttestationSummary",
    "BomArtifact",
    "BomNode",
    "Coercion",
    "Contract",
    "ContractRegistry",
    "Cost",
    "NodeProofRef",
    "NodeRuntimeFacts",
    "RunBom",
    "TypeRegistry",
    "__version__",
    "attestation_satisfies",
    "core_contract_registry",
    "core_type_registry",
    "meet_attestation",
    "parse_manifest",
]
