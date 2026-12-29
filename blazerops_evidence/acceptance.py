"""Layer 3 — Final-acceptance record for ``statistical_comparison`` (pure Python; only
``paired_bootstrap`` needs numpy).

Preserves bit-for-bit ``evidence_hash``, ``paired_bootstrap``, ``decide``,
``judge``, ``verify``, and ``parse_record`` compatibility with stored legacy
CSDP acceptance records while extending the envelope with:
- neutral ``schema_version = "1.0"`` on write (readers accept legacy ``csdp_version`` forever);
- optional Layer 2 linkage: ``bom_ref``, ``data_profile_ref``, and
  ``required_attestation`` / ``observed_attestation`` enforcement (when unset,
  omitted from canonical manifest JSON so historical ``evidence_hash`` values
  remain byte-identical).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from blazerops_evidence.bom import SCHEMA_VERSION
from blazerops_evidence.proof import (
    AttestationLevel,
    Cost,
    attestation_satisfies,
    parse_attestation_level,
    parse_cost,
)

PAIRED_BOOTSTRAP = "paired_bootstrap"
CRITERIA = 2  # the absolute limit and the relative margin

# Registered reason codes.
SUPPORT_BELOW_MINIMUM = "support_below_minimum"
STATISTICS_UNAVAILABLE = "statistics_unavailable"
STATISTICS_NONFINITE = "statistics_nonfinite"
STATISTICS_INCONSISTENT = "statistics_inconsistent"
METRIC_DISAGREES = "metric_disagrees"
IDENTITIES_CHANGED = "identities_changed"
TEST_DATA_NOT_HIDDEN_AT_RUN = "test_data_not_hidden_at_run"
ATTESTATION_INSUFFICIENT = "attestation_insufficient"
INCONCLUSIVE = "inconclusive"
ABSOLUTE_LIMIT_MET = "absolute_limit_met"
ABSOLUTE_LIMIT_EXCEEDED = "absolute_limit_exceeded"
RELATIVE_MARGIN_MET = "relative_margin_met"
RELATIVE_MARGIN_EXCEEDED = "relative_margin_exceeded"

REASONS = frozenset({
    SUPPORT_BELOW_MINIMUM, STATISTICS_UNAVAILABLE, STATISTICS_NONFINITE, STATISTICS_INCONSISTENT,
    METRIC_DISAGREES, IDENTITIES_CHANGED, TEST_DATA_NOT_HIDDEN_AT_RUN, ATTESTATION_INSUFFICIENT,
    INCONCLUSIVE, ABSOLUTE_LIMIT_MET, ABSOLUTE_LIMIT_EXCEEDED, RELATIVE_MARGIN_MET,
    RELATIVE_MARGIN_EXCEEDED,
})

SCOPE_INPUTS = "inputs"

DEFAULT_ISOLATION_LIMITATION = (
    "Test data was hidden from the training step's inputs. Other steps or orchestration agents "
    "could still read it, so information can reach training indirectly through prompts, briefs, "
    "or feedback.")

TEST_DATA_LIMITATION = (
    "Test data was hidden from the training node's sandbox, authoring session and data tools. "
    "Other nodes and the shared Architect could read it, so knowledge can still reach the trainer "
    "through briefs or feedback.")

METRIC_REL_TOL = 1e-6
METRIC_ABS_TOL = 1e-9


class Verdict(str, Enum):
    """Three-valued acceptance verdict. Undecided attempts carry ``None``."""

    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

    def __str__(self) -> str:
        return self.value


VERDICT_UNSPECIFIED = "VERDICT_UNSPECIFIED"


@dataclass(frozen=True)
class BomRef:
    """Reference from a Layer 3 evaluation to its Layer 2 ``RunBom``."""

    run_id: str
    bom_digest: str = ""

    def to_manifest(self) -> dict:
        out = {"run_id": self.run_id}
        if self.bom_digest:
            out["bom_digest"] = self.bom_digest
        return out


def parse_bom_ref(doc: dict | None) -> BomRef | None:
    if doc is None:
        return None
    return BomRef(run_id=doc["run_id"], bom_digest=doc.get("bom_digest", ""))


# ---- the manifest: everything frozen before the evaluation runs --------------------------------


@dataclass
class ArtifactRef:
    """A RunBom artifact by id and content hash (``sha256:<hex>``)."""

    id: str
    content_hash: str = ""


@dataclass
class Producer:
    """The node that made a candidate or baseline."""

    run_id: str = ""
    node_key: str = ""
    code_artifact_id: str = ""
    kernel: str = ""
    kernel_version: str = ""
    params_hash: str = ""


@dataclass
class Subject:
    """The candidate under test, or the baseline it is compared with."""

    artifact: ArtifactRef
    producer: Producer = field(default_factory=Producer)


@dataclass
class Evaluator:
    """The pinned evaluation code and its runtime image."""

    code_artifact_id: str = ""
    kernel: str = ""
    kernel_version: str = ""
    image_digest: str = ""


@dataclass
class TestSetProducer:
    """The pipeline node, in its run, whose output is the test set."""

    __test__ = False

    run_id: str = ""
    node_key: str = ""


@dataclass
class TestSet:
    """The test data the candidate is judged on: one whole artifact."""

    __test__ = False

    artifact_id: str
    content_hash: str = ""
    producer: TestSetProducer | None = None

    def to_manifest(self) -> dict:
        out: dict = {"artifact_id": self.artifact_id, "content_hash": self.content_hash}
        if self.producer is not None:
            out["producer"] = {"run_id": self.producer.run_id, "node_key": self.producer.node_key}
        return out


@dataclass
class Metric:
    """The canonical metric: the mean over examples of a per-example value, by exact name."""

    name: str
    higher_better: bool = False


@dataclass
class DecisionRule:
    """The predeclared limits; each criterion is judged at ``bound_level(confidence)``."""

    min_support: int
    absolute_limit: float
    relative_margin: float
    confidence: float


@dataclass
class Uncertainty:
    method: str = PAIRED_BOOTSTRAP
    resamples: int = 2000
    repetitions: int = 1


@dataclass
class RetryPolicy:
    infrastructure_max: int = 0


@dataclass
class AcceptanceManifest:
    """Frozen manifest for a ``statistical_comparison`` acceptance evaluation."""

    protocol_id: str
    protocol_version: str
    candidate: Subject
    baseline: Subject
    evaluator: Evaluator
    test_set: TestSet
    metric: Metric
    decision: DecisionRule
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    per_example_file: str = ""
    bom_ref: BomRef | None = None
    data_profile_ref: str = ""
    required_attestation: AttestationLevel | None = None

    def to_manifest(self) -> dict:
        """Canonical JSON form. Optional Layer 2 linkage keys are emitted only
        when set so legacy manifests retain bit-for-bit identical hashes."""
        out: dict = {
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "candidate": _subject(self.candidate),
            "baseline": _subject(self.baseline),
            "evaluator": {
                "code_artifact_id": self.evaluator.code_artifact_id,
                "kernel": self.evaluator.kernel,
                "kernel_version": self.evaluator.kernel_version,
                "image_digest": self.evaluator.image_digest,
            },
            "test_set": self.test_set.to_manifest(),
            "metric": {"name": self.metric.name, "higher_better": self.metric.higher_better},
            "decision": {
                "min_support": str(self.decision.min_support),
                "absolute_limit": _double(self.decision.absolute_limit),
                "relative_margin": _double(self.decision.relative_margin),
                "confidence": _double(self.decision.confidence),
            },
            "uncertainty": {
                "method": self.uncertainty.method,
                "resamples": str(self.uncertainty.resamples),
                "repetitions": str(self.uncertainty.repetitions),
            },
            "retry": {"infrastructure_max": str(self.retry.infrastructure_max)},
            "per_example_file": self.per_example_file,
        }
        if self.bom_ref is not None:
            out["bom_ref"] = self.bom_ref.to_manifest()
        if self.data_profile_ref:
            out["data_profile_ref"] = self.data_profile_ref
        if self.required_attestation is not None:
            out["required_attestation"] = self.required_attestation.value
        return out


def _ref(a: ArtifactRef) -> dict:
    return {"id": a.id, "content_hash": a.content_hash}


def _subject(s: Subject) -> dict:
    p = s.producer
    return {
        "artifact": _ref(s.artifact),
        "producer": {
            "run_id": p.run_id, "node_key": p.node_key, "code_artifact_id": p.code_artifact_id,
            "kernel": p.kernel, "kernel_version": p.kernel_version, "params_hash": p.params_hash,
        },
    }


def _double(x: float) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value {x!r} cannot appear in a canonical manifest")
    return x


def canonical_bytes(document: dict) -> bytes:
    """The canonical serialization: compact JSON, UTF-8, keys in the order given."""
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def evidence_hash(manifest: AcceptanceManifest) -> str:
    """``sha256:<hex>`` of the manifest's canonical JSON: the identity of what is judged."""
    return "sha256:" + hashlib.sha256(canonical_bytes(manifest.to_manifest())).hexdigest()


# ---- the statistics ----------------------------------------------------------------------------


@dataclass
class Bounds:
    mean: float
    lower: float
    upper: float


@dataclass
class Statistics:
    """Computed on the test rows; only these leave."""

    n: int
    candidate: Bounds
    baseline: Bounds
    difference: Bounds
    level: float
    resamples: int
    seed: int
    reported_metric: float | None = None

    def to_manifest(self) -> dict:
        out = {
            "n": str(self.n),
            "candidate": _bounds(self.candidate),
            "baseline": _bounds(self.baseline),
            "difference": _bounds(self.difference),
            "level": self.level,
            "resamples": str(self.resamples),
            "seed": str(self.seed),
        }
        if self.reported_metric is not None:  # proto3 optional: omitted when unset
            out["reported_metric"] = self.reported_metric
        return out


def _bounds(b: Bounds) -> dict:
    return {"mean": b.mean, "lower": b.lower, "upper": b.upper}


def bound_level(confidence: float, criteria: int = CRITERIA) -> float:
    """The one-sided level of each bound: a Bonferroni split of the family-wise confidence."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return 1.0 - (1.0 - confidence) / criteria


def seed_from(evidence_hash_value: str) -> int:
    """The resampling seed: the first 64 bits of the evidence hash, so a re-run gives equal numbers."""
    digest = evidence_hash_value.split(":", 1)[-1]
    if len(digest) < 16:
        raise ValueError("evidence hash too short to derive a seed")
    return int(digest[:16], 16)


_GAMMA = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_BATCH_DRAWS = 1 << 20


def _numpy():
    try:
        import numpy  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise ImportError("blazerops_evidence.acceptance.paired_bootstrap needs numpy: "
                          "pip install 'blazerops-evidence[bootstrap]'") from exc
    return numpy


def _resample_indices(seed: int, start: int, count: int, n: int):
    np = _numpy()
    u64 = np.uint64
    z = np.arange(start + 1, start + count + 1, dtype=u64)
    z *= u64(_GAMMA)
    z += u64(seed)
    z ^= z >> u64(30)
    z *= u64(_MIX1)
    z ^= z >> u64(27)
    z *= u64(_MIX2)
    z ^= z >> u64(31)
    low = (z & u64(0xFFFFFFFF)) * u64(n) >> u64(32)
    z >>= u64(32)
    z *= u64(n)
    z += low
    z >>= u64(32)
    return z


def paired_bootstrap(candidate: Sequence[float], baseline: Sequence[float], *, resamples: int,
                     level: float, seed: int) -> Statistics:
    """Paired percentile bootstrap of candidate mean, baseline mean, and difference."""
    n = len(candidate)
    if n == 0:
        raise ValueError("no examples")
    if len(baseline) != n:
        raise ValueError("candidate and baseline must have one value per example")
    if n >= 1 << 32:
        raise ValueError("at most 2**32 - 1 examples")
    if resamples < 1 or not 0.5 < level < 1.0:
        raise ValueError("resamples must be positive and level in (0.5, 1)")
    if not 0 <= seed < 1 << 64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    np = _numpy()
    cand = np.asarray(candidate, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    if cand.shape != (n,) or base.shape != (n,):
        raise ValueError("per-example values must be flat sequences of numbers")
    if not (np.isfinite(cand).all() and np.isfinite(base).all()):
        raise ValueError("per-example values must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        diff = cand - base
        series = (cand, base, diff)
        replicates = np.empty((3, resamples))
        per_batch = max(1, _BATCH_DRAWS // n)
        for first in range(0, resamples, per_batch):
            count = min(per_batch, resamples - first)
            idx = _resample_indices(seed, first * n, count * n, n).view(np.int64).reshape(count, n)
            for row, values in enumerate(series):
                replicates[row, first:first + count] = values.take(idx).mean(axis=1)
    replicates.sort(axis=1)
    k = math.ceil(level * resamples)

    def bounds(row: int) -> Bounds:
        return Bounds(mean=math.fsum(series[row].tolist()) / n,
                      lower=float(replicates[row, resamples - k]), upper=float(replicates[row, k - 1]))

    return Statistics(n=n, candidate=bounds(0), baseline=bounds(1), difference=bounds(2),
                      level=level, resamples=resamples, seed=seed)


# ---- the decision ------------------------------------------------------------------------------


@dataclass
class HiddenFrom:
    """A node, in one run, from which the test set was hidden in every execution listed."""

    node_key: str
    run_id: str
    executions: list[str] = field(default_factory=list)
    scope: str = SCOPE_INPUTS


@dataclass
class Isolation:
    """The nodes the test set was hidden from."""

    hidden_from: list[HiddenFrom] = field(default_factory=list)

    def to_manifest(self) -> dict:
        return {"hidden_from": [
            {"node_key": h.node_key, "run_id": h.run_id, "executions": list(h.executions),
             "scope": h.scope}
            for h in self.hidden_from
        ]}


@dataclass
class Evidence:
    """Facts the deployment attests about the attempt."""

    identities_match: bool
    statistics_error: str = ""
    prior_verdicts_for_protocol: int = 0
    isolation: Isolation = field(default_factory=Isolation)
    observed_attestation: AttestationLevel | None = None

    def to_manifest(self) -> dict:
        out: dict = {
            "identities_match": self.identities_match,
            "statistics_error": self.statistics_error,
            "prior_verdicts_for_protocol": str(self.prior_verdicts_for_protocol),
            "isolation": self.isolation.to_manifest(),
        }
        if self.observed_attestation is not None:
            out["observed_attestation"] = self.observed_attestation.value
        return out


def _test_data_hidden(manifest: AcceptanceManifest, isolation: Isolation) -> bool:
    p = manifest.candidate.producer
    return bool(p.node_key and p.run_id) and any(
        h.node_key == p.node_key and h.run_id == p.run_id and h.scope == SCOPE_INPUTS
        and len(h.executions) > 0
        for h in isolation.hidden_from)


def _all_finite(s: Statistics) -> bool:
    values = [s.level] + [v for b in (s.candidate, s.baseline, s.difference)
                          for v in (b.mean, b.lower, b.upper)]
    if s.reported_metric is not None:
        values.append(s.reported_metric)
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _consistent(manifest: AcceptanceManifest, s: Statistics) -> bool:
    ordered = all(b.lower <= b.mean <= b.upper for b in (s.candidate, s.baseline, s.difference))
    return (ordered
            and math.isclose(s.level, bound_level(manifest.decision.confidence), abs_tol=1e-12)
            and s.resamples == manifest.uncertainty.resamples
            and s.seed == seed_from(evidence_hash(manifest)))


def decide(manifest: AcceptanceManifest, evidence: Evidence,
           statistics: Statistics | None) -> tuple[Verdict, list[str]]:
    """The reference decision rule: exactly one verdict and its reasons."""
    unfit = []
    if not evidence.identities_match:
        unfit.append(IDENTITIES_CHANGED)
    if not _test_data_hidden(manifest, evidence.isolation):
        unfit.append(TEST_DATA_NOT_HIDDEN_AT_RUN)
    if manifest.required_attestation is not None:
        observed = evidence.observed_attestation or AttestationLevel.UNATTESTED
        if not attestation_satisfies(observed, manifest.required_attestation):
            unfit.append(ATTESTATION_INSUFFICIENT)
    if evidence.statistics_error or statistics is None:
        return Verdict.INSUFFICIENT_EVIDENCE, unfit + [STATISTICS_UNAVAILABLE]
    if not _all_finite(statistics):
        unfit.append(STATISTICS_NONFINITE)
    elif not _consistent(manifest, statistics):
        unfit.append(STATISTICS_INCONSISTENT)
    else:
        if statistics.n < manifest.decision.min_support:
            unfit.append(SUPPORT_BELOW_MINIMUM)
        if statistics.reported_metric is not None and not math.isclose(
                statistics.reported_metric, statistics.candidate.mean,
                rel_tol=METRIC_REL_TOL, abs_tol=METRIC_ABS_TOL):
            unfit.append(METRIC_DISAGREES)
    if unfit:
        return Verdict.INSUFFICIENT_EVIDENCE, unfit

    d, cand, diff = manifest.decision, statistics.candidate, statistics.difference
    if manifest.metric.higher_better:
        abs_met, abs_exceeded = cand.lower >= d.absolute_limit, cand.upper < d.absolute_limit
        rel_met, rel_exceeded = diff.lower >= -d.relative_margin, diff.upper < -d.relative_margin
    else:
        abs_met, abs_exceeded = cand.upper <= d.absolute_limit, cand.lower > d.absolute_limit
        rel_met, rel_exceeded = diff.upper <= d.relative_margin, diff.lower > d.relative_margin
    if abs_exceeded or rel_exceeded:
        return Verdict.FAIL, ([ABSOLUTE_LIMIT_EXCEEDED] if abs_exceeded else []) + (
            [RELATIVE_MARGIN_EXCEEDED] if rel_exceeded else [])
    if abs_met and rel_met:
        return Verdict.PASS, [ABSOLUTE_LIMIT_MET, RELATIVE_MARGIN_MET]
    return Verdict.INSUFFICIENT_EVIDENCE, [INCONCLUSIVE]


# ---- the record ----------------------------------------------------------------------------------


@dataclass
class Attempt:
    number: int = 1
    pipeline_run_id: str = ""
    node_key: str = ""
    component_run_id: str = ""


@dataclass
class AcceptanceRecord:
    """Layer 3 ``statistical_comparison`` acceptance record."""

    manifest: AcceptanceManifest
    evidence: Evidence
    attempt: Attempt = field(default_factory=Attempt)
    statistics: Statistics | None = None
    verdict: Verdict | None = None
    reasons: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    cost: Cost | None = None
    decided_at: str = ""
    evidence_hash: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.evidence_hash:
            self.evidence_hash = evidence_hash(self.manifest)

    def to_manifest(self) -> dict:
        """Canonical JSON form; writes neutral ``schema_version``."""
        out: dict = {
            "schema_version": self.schema_version,
            "evidence_hash": self.evidence_hash,
            "manifest": self.manifest.to_manifest(),
            "attempt": {
                "number": str(self.attempt.number),
                "pipeline_run_id": self.attempt.pipeline_run_id,
                "node_key": self.attempt.node_key,
                "component_run_id": self.attempt.component_run_id,
            },
            "evidence": self.evidence.to_manifest(),
        }
        if self.statistics is not None:
            out["statistics"] = self.statistics.to_manifest()
        out["verdict"] = self.verdict.value if self.verdict else VERDICT_UNSPECIFIED
        out["reasons"] = list(self.reasons)
        out["limitations"] = list(self.limitations)
        if self.cost is not None:
            out["cost"] = self.cost.to_manifest()
        out["decided_at"] = self.decided_at
        return out


def judge(manifest: AcceptanceManifest, evidence: Evidence, statistics: Statistics | None,
          **record_fields) -> AcceptanceRecord:
    """A decided record: the verdict and reasons are always ``decide``'s, never supplied."""
    verdict, reasons = decide(manifest, evidence, statistics)
    return AcceptanceRecord(manifest=manifest, evidence=evidence, statistics=statistics,
                            verdict=verdict, reasons=reasons, **record_fields)


def verify(record: AcceptanceRecord, *, required_limitation: str | None = None) -> list[str]:
    """Re-check a record from what it carries. Empty means verified."""
    problems = []
    if record.evidence_hash != evidence_hash(record.manifest):
        problems.append("evidence_hash does not match the manifest")
    s = record.statistics
    if s is not None and record.evidence.statistics_error:
        problems.append("statistics present beside a statistics_error")
    if record.verdict is not None:
        verdict, reasons = decide(record.manifest, record.evidence, s)
        if verdict != record.verdict:
            problems.append(f"verdict {record.verdict.value} is not the rule's {verdict.value}")
        elif reasons != record.reasons:
            problems.append(f"reasons {record.reasons} are not the rule's {reasons}")
    unknown = [r for r in record.reasons if r not in REASONS]
    if unknown:
        problems.append(f"unregistered reasons {unknown}")
    if required_limitation is None:
        if TEST_DATA_LIMITATION not in record.limitations:
            problems.append("limitations lack the standard test-data limitation")
    elif required_limitation not in record.limitations:
        problems.append("limitations lack the required isolation limitation")
    return problems


# ---- parsing ---------------------------------------------------------------------------------------


def parse_acceptance_manifest(doc: dict) -> AcceptanceManifest:
    """Parse a canonical manifest. Raises ``ValueError`` on a missing field."""
    try:
        decision, uncertainty = doc["decision"], doc.get("uncertainty", {})
        req_att = doc.get("required_attestation")
        return AcceptanceManifest(
            protocol_id=doc["protocol_id"],
            protocol_version=doc["protocol_version"],
            candidate=_parse_subject(doc["candidate"]),
            baseline=_parse_subject(doc["baseline"]),
            evaluator=Evaluator(**{k: doc.get("evaluator", {}).get(k, "") for k in (
                "code_artifact_id", "kernel", "kernel_version", "image_digest")}),
            test_set=_parse_test_set(doc["test_set"]),
            metric=Metric(name=doc["metric"]["name"],
                          higher_better=bool(doc["metric"].get("higher_better", False))),
            decision=DecisionRule(min_support=int(decision["min_support"]),
                                  absolute_limit=float(decision["absolute_limit"]),
                                  relative_margin=float(decision["relative_margin"]),
                                  confidence=float(decision["confidence"])),
            uncertainty=Uncertainty(method=uncertainty.get("method", PAIRED_BOOTSTRAP),
                                    resamples=int(uncertainty.get("resamples", 2000)),
                                    repetitions=int(uncertainty.get("repetitions", 1))),
            retry=RetryPolicy(infrastructure_max=int(doc.get("retry", {}).get(
                "infrastructure_max", 0))),
            per_example_file=doc.get("per_example_file", ""),
            bom_ref=parse_bom_ref(doc.get("bom_ref")),
            data_profile_ref=doc.get("data_profile_ref", ""),
            required_attestation=None if req_att is None else parse_attestation_level(req_att),
        )
    except KeyError as exc:
        raise ValueError(f"acceptance manifest missing required field: {exc}") from exc


def _parse_ref(doc: dict) -> ArtifactRef:
    return ArtifactRef(id=doc["id"], content_hash=doc.get("content_hash", ""))


def _parse_test_set(doc: dict) -> TestSet:
    p = doc.get("producer")
    return TestSet(artifact_id=doc["artifact_id"], content_hash=doc.get("content_hash", ""),
                   producer=None if p is None else TestSetProducer(run_id=p.get("run_id", ""),
                                                                   node_key=p.get("node_key", "")))


def parse_isolation(doc: dict | None) -> Isolation:
    try:
        return Isolation(hidden_from=[
            HiddenFrom(node_key=h["node_key"], run_id=h["run_id"],
                       executions=[str(x) for x in h.get("executions", [])],
                       scope=h.get("scope", ""))
            for h in (doc or {}).get("hidden_from", [])
        ])
    except KeyError as exc:
        raise ValueError(f"isolation entry missing required field: {exc}") from exc


def _parse_subject(doc: dict) -> Subject:
    p = doc.get("producer", {})
    return Subject(artifact=_parse_ref(doc["artifact"]), producer=Producer(**{k: p.get(k, "") for k in (
        "run_id", "node_key", "code_artifact_id", "kernel", "kernel_version", "params_hash")}))


def _parse_bounds(doc: dict) -> Bounds:
    return Bounds(mean=float(doc["mean"]), lower=float(doc["lower"]), upper=float(doc["upper"]))


def parse_record(doc: dict) -> AcceptanceRecord:
    """Parse a canonical record (accepts both ``schema_version`` and legacy ``csdp_version``)."""
    try:
        raw = doc.get("verdict", VERDICT_UNSPECIFIED)
        if raw == VERDICT_UNSPECIFIED:
            verdict = None
        else:
            try:
                verdict = Verdict(raw)
            except ValueError:
                raise ValueError(f"unknown verdict {raw!r}") from None
        s = doc.get("statistics")
        statistics = None if s is None else Statistics(
            n=int(s["n"]), candidate=_parse_bounds(s["candidate"]),
            baseline=_parse_bounds(s["baseline"]), difference=_parse_bounds(s["difference"]),
            level=float(s["level"]), resamples=int(s["resamples"]), seed=int(s["seed"]),
            reported_metric=None if s.get("reported_metric") is None else float(s["reported_metric"]))
        e, a = doc["evidence"], doc.get("attempt", {})
        obs_att = e.get("observed_attestation")
        version = doc.get("schema_version") or doc.get("csdp_version") or SCHEMA_VERSION
        return AcceptanceRecord(
            manifest=parse_acceptance_manifest(doc["manifest"]),
            evidence=Evidence(
                identities_match=bool(e["identities_match"]),
                statistics_error=e.get("statistics_error", ""),
                prior_verdicts_for_protocol=int(e.get("prior_verdicts_for_protocol", 0)),
                isolation=parse_isolation(e.get("isolation")),
                observed_attestation=None if obs_att is None else parse_attestation_level(obs_att)),
            attempt=Attempt(number=int(a.get("number", 1)), pipeline_run_id=a.get("pipeline_run_id", ""),
                            node_key=a.get("node_key", ""), component_run_id=a.get("component_run_id", "")),
            statistics=statistics, verdict=verdict, reasons=list(doc.get("reasons", [])),
            limitations=list(doc.get("limitations", [])),
            cost=parse_cost(doc.get("cost")),
            decided_at=doc.get("decided_at", ""),
            evidence_hash=doc["evidence_hash"],
            schema_version=str(version),
        )
    except KeyError as exc:
        raise ValueError(f"acceptance record missing required field: {exc}") from exc


__all__ = [
    "ATTESTATION_INSUFFICIENT", "DEFAULT_ISOLATION_LIMITATION", "PAIRED_BOOTSTRAP", "REASONS",
    "SCOPE_INPUTS", "TEST_DATA_LIMITATION", "TEST_DATA_NOT_HIDDEN_AT_RUN", "VERDICT_UNSPECIFIED",
    "AcceptanceManifest", "AcceptanceRecord", "ArtifactRef", "Attempt", "BomRef", "Bounds",
    "Cost", "DecisionRule", "Evaluator", "Evidence", "HiddenFrom", "Isolation", "Metric",
    "Producer", "RetryPolicy", "Statistics", "Subject", "TestSet", "TestSetProducer",
    "Uncertainty", "Verdict", "bound_level", "canonical_bytes", "decide", "evidence_hash",
    "judge", "paired_bootstrap", "parse_acceptance_manifest", "parse_bom_ref",
    "parse_isolation", "parse_record", "seed_from", "verify",
]
