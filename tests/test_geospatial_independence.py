"""Unit tests for geospatial spatial/temporal disjointness checks and neutral OSS verification."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

import blazerops_evidence as ev
from blazerops_evidence.modules.geospatial import (
    check_spatial_disjointness,
    check_temporal_disjointness,
)


def test_spatial_disjointness_clean_direct_and_buffer_overlap():
    # Clean disjoint cells
    ok = check_spatial_disjointness(["h3:a", "h3:b"], ["h3:c", "h3:d"])
    assert ok.passed is True
    assert ok.support_n == 2
    assert ok.observed == {"direct_overlap": 0, "buffer_overlap": 0}

    # Direct cell overlap caught
    direct = check_spatial_disjointness(["h3:a", "h3:b"], ["h3:b", "h3:c"])
    assert direct.passed is False
    assert direct.observed["direct_overlap"] == 1
    assert "direct overlap" in direct.detail

    # Buffer-adjacent overlap caught (spatial autocorrelation leakage)
    neighbors = {"h3:a": ["h3:b"], "h3:b": ["h3:a", "h3:c"], "h3:c": ["h3:b", "h3:d"]}
    buf = check_spatial_disjointness(["h3:a", "h3:b"], ["h3:c", "h3:d"], buffer_neighbors=neighbors)
    assert buf.passed is False
    assert buf.observed == {"direct_overlap": 0, "buffer_overlap": 1}
    assert "buffer-adjacent" in buf.detail

    # Empty split fails closed with explanatory detail
    empty = check_spatial_disjointness(["h3:a"], [])
    assert empty.passed is False
    assert empty.detail == "empty train or test cells"


def test_temporal_disjointness_and_integration_with_evaluation_record():
    ok = check_temporal_disjointness(
        ["2026-01-01T00:00:00Z", datetime(2026, 1, 15, tzinfo=timezone.utc)],
        ["2026-02-01T00:00:00Z", "2026-02-10T00:00:00Z"],
        min_gap_seconds=86400,
    )
    assert ok.passed is True
    assert ok.support_n == 2

    # Same acquisition pass fails
    same_pass = check_temporal_disjointness(["2026-01-15T00:00:00Z"], ["2026-01-15T00:00:00Z"])
    assert same_pass.passed is False

    # Insufficient buffer gap fails
    too_close = check_temporal_disjointness([1000.0], [1050.0], min_gap_seconds=100.0)
    assert too_close.passed is False

    with pytest.raises(ValueError, match="non-finite"):
        check_temporal_disjointness([float("nan")], [1.0])

    # Naive datetimes and timezone-less ISO strings fail closed
    with pytest.raises(ValueError, match="timezone-naive"):
        check_temporal_disjointness([datetime(2026, 1, 15, 10, 0)], ["2026-01-15T10:00:00Z"])
    with pytest.raises(ValueError, match="timezone-naive"):
        check_temporal_disjointness(["2026-01-15T10:00:00"], ["2026-01-15T10:00:00Z"])
    with pytest.raises(ValueError, match="timezone-naive"):
        check_temporal_disjointness(["2026-01-15"], ["2026-01-16T00:00:00Z"])

    # End-to-end Layer 3 EvaluationRecord with both checks
    manifest = ev.EvaluationManifest(
        protocol_id="geo-split-guard",
        protocol_version="1",
        protocol_kind=ev.ProtocolKind.RULE_AND_INVARIANT,
        subject=ev.ArtifactRef(id="model-geo-1", content_hash="sha256:m1"),
        required_attestation=ev.AttestationLevel.SELF_ATTESTED,
        rule_checks=[
            ev.RuleCheckSpec(check_id="geo.spatial_disjointness", kind="invariant", min_support=2),
            ev.RuleCheckSpec(check_id="geo.temporal_disjointness", kind="invariant", min_support=2),
        ],
    )
    rec_pass = ev.judge_evaluation(
        manifest,
        ev.EvaluationEvidence(
            identities_match=True,
            observed_attestation=ev.AttestationLevel.SELF_ATTESTED,
            rule_outcomes=[
                check_spatial_disjointness(["c1", "c2"], ["c3", "c4"]),
                ok,
            ],
        ),
    )
    assert rec_pass.verdict is ev.Verdict.PASS
    assert ev.verify_evaluation(rec_pass) == []

    rec_fail = ev.judge_evaluation(
        manifest,
        ev.EvaluationEvidence(
            identities_match=True,
            observed_attestation=ev.AttestationLevel.SELF_ATTESTED,
            rule_outcomes=[
                check_spatial_disjointness(["c1", "c2"], ["c2", "c4"]),
                ok,
            ],
        ),
    )
    assert rec_fail.verdict is ev.Verdict.FAIL
    assert ev.verify_evaluation(rec_fail) == []


def test_verify_accepts_neutral_default_isolation_limitation_when_requested():
    manifest = ev.AcceptanceManifest(
        protocol_id="oss-geo-eval",
        protocol_version="1",
        candidate=ev.Subject(
            artifact=ev.ArtifactRef(id="cand", content_hash="sha256:c1"),
            producer=ev.Producer(run_id="r1", node_key="train"),
        ),
        baseline=ev.Subject(artifact=ev.ArtifactRef(id="base", content_hash="sha256:b1")),
        evaluator=ev.Evaluator(kernel="eval-iou", kernel_version="1", image_digest="sha256:img"),
        test_set=ev.TestSet(artifact_id="test-tiles", content_hash="sha256:t1"),
        metric=ev.Metric(name="iou", higher_better=True),
        decision=ev.DecisionRule(min_support=20, absolute_limit=0.60, relative_margin=0.0, confidence=0.95),
        uncertainty=ev.Uncertainty(resamples=200),
    )
    seed = ev.seed_from(ev.evidence_hash(manifest))
    lvl = ev.bound_level(0.95)
    stats = ev.paired_bootstrap(
        [0.80 + 0.01 * (i % 4) for i in range(30)],
        [0.68 + 0.015 * (i % 3) for i in range(30)],
        resamples=200, level=lvl, seed=seed,
    )
    evidence = ev.Evidence(
        identities_match=True,
        isolation=ev.Isolation(hidden_from=[ev.HiddenFrom(node_key="train", run_id="r1", executions=["ex1"])]),
    )
    rec = ev.judge(manifest, evidence, stats, limitations=[ev.DEFAULT_ISOLATION_LIMITATION])
    assert rec.verdict is ev.Verdict.PASS
    # Default verify requires BlazerOps TEST_DATA_LIMITATION (backward compat)
    assert ev.verify(rec) == ["limitations lack the standard test-data limitation"]
    # OSS verify passes cleanly with neutral DEFAULT_ISOLATION_LIMITATION
    assert ev.verify(rec, required_limitation=ev.DEFAULT_ISOLATION_LIMITATION) == []
