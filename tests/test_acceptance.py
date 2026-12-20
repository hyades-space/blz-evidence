"""csdp.acceptance — the final-acceptance record, its reference rule, and parity with acceptance.proto.

Pure-layer tests: no compiled core, no protobuf toolchain (the proto is parsed as text).
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import random
import re

import pytest

from hyades_evidence import acceptance as acc
from hyades_evidence.acceptance import (
    AcceptanceManifest,
    AcceptanceRecord,
    ArtifactRef,
    Attempt,
    Bounds,
    Cost,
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
    parse_isolation,
    parse_record,
    seed_from,
    verify,
)

H = "sha256:" + "ab" * 32


def manifest(**over) -> AcceptanceManifest:
    """The canary protocol of HYA-1121 (§10.1), with a small resample count for speed."""
    m = AcceptanceManifest(
        protocol_id="regression-canary-acceptance",
        protocol_version="1",
        candidate=Subject(ArtifactRef("cand", "sha256:" + "11" * 32),
                          Producer("run-1", "fit_candidate", "code-1", "canary.fit_regressor", "1",
                                   "sha256:" + "21" * 32)),
        baseline=Subject(ArtifactRef("base", "sha256:" + "12" * 32),
                         Producer("run-1", "fit_baseline", "code-1", "canary.fit_regressor", "1",
                                  "sha256:" + "22" * 32)),
        evaluator=Evaluator("code-eval", "canary.evaluate", "1", "sha256:" + "33" * 32),
        test_set=TestSet("h1", "sha256:" + "44" * 32, TestSetProducer("run-1", "silver_test")),
        metric=Metric("holdout_mse", higher_better=False),
        decision=DecisionRule(min_support=200, absolute_limit=0.2, relative_margin=0.01,
                              confidence=0.95),
        uncertainty=Uncertainty("paired_bootstrap", resamples=200, repetitions=1),
        retry=RetryPolicy(infrastructure_max=2),
        per_example_file="per_example.csv",
    )
    for key, value in over.items():
        setattr(m, key, value)
    return m


def hidden(node_key: str = "fit_candidate", run_id: str = "run-1", executions=("job-1", "job-2"),
           scope: str = "inputs") -> Isolation:
    """The test set was hidden from the candidate's node in every execution of it in run-1."""
    return Isolation([HiddenFrom(node_key, run_id, list(executions), scope)])


def clean(**over) -> Evidence:
    return Evidence(**{"identities_match": True, "isolation": hidden(), **over})


def stats_for(m: AcceptanceManifest, cand, base, *, reported: float | None = None) -> Statistics:
    s = paired_bootstrap(cand, base, resamples=m.uncertainty.resamples,
                         level=bound_level(m.decision.confidence), seed=seed_from(evidence_hash(m)))
    s.reported_metric = reported
    return s


def canary_losses(n: int, *, slope: float, intercept: float, seed: int) -> list[float]:
    """Per-example squared errors of y_hat = slope*x + intercept on y = 2x + 1 + N(0, 0.05)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        x = rng.uniform(-1.0, 1.0)
        y = 2.0 * x + 1.0 + rng.gauss(0.0, 0.05)
        out.append((slope * x + intercept - y) ** 2)
    return out


def made(m: AcceptanceManifest, s: Statistics, **evidence) -> Statistics:
    """Statistics stamped for `m` (its level, resamples and seed) with chosen bounds."""
    return Statistics(n=s.n, candidate=s.candidate, baseline=s.baseline, difference=s.difference,
                      level=bound_level(m.decision.confidence), resamples=m.uncertainty.resamples,
                      seed=seed_from(evidence_hash(m)), reported_metric=s.reported_metric)


def fixed(m: AcceptanceManifest, *, cand: tuple, diff: tuple, n: int = 400,
          reported: float | None = None) -> Statistics:
    """Statistics for `m` with explicit (lower, mean, upper) for the candidate and the difference;
    the baseline's bounds are the candidate's, shifted to the baseline's mean."""
    lo, mean, hi = cand
    dlo, dmean, dhi = diff
    bmean = mean - dmean
    return Statistics(n=n, candidate=Bounds(mean, lo, hi),
                      baseline=Bounds(bmean, bmean - (mean - lo), bmean + (hi - mean)),
                      difference=Bounds(dmean, dlo, dhi), level=bound_level(m.decision.confidence),
                      resamples=m.uncertainty.resamples, seed=seed_from(evidence_hash(m)),
                      reported_metric=reported)


def test_int64_fields_are_strings_and_doubles_numbers():
    d = manifest().to_manifest()
    assert d["decision"]["min_support"] == "200" and d["decision"]["absolute_limit"] == 0.2
    assert d["uncertainty"]["resamples"] == "200" and d["retry"]["infrastructure_max"] == "2"


def test_canonical_bytes_are_compact_utf8_in_given_order():
    assert canonical_bytes({"b": 1, "a": "é"}) == '{"b":1,"a":"é"}'.encode("utf-8")
    with pytest.raises(ValueError):
        canonical_bytes({"x": float("nan")})


def test_evidence_hash_is_the_sha256_of_the_canonical_manifest():
    import hashlib

    m = manifest()
    want = "sha256:" + hashlib.sha256(canonical_bytes(m.to_manifest())).hexdigest()
    assert evidence_hash(m) == want
    assert evidence_hash(manifest()) == want  # deterministic


def test_evidence_hash_known_answer():
    """Pinned: the canonical bytes must never drift, or every stored record stops verifying.

    Re-pinned once for the test-set record (C1, HYA-1121) before the v1 schema was released; the
    value equals the sha256 of the manifest's canonical JSON written out by hand.
    """
    assert evidence_hash(manifest()) == (
        "sha256:48a9ac69360848b9b8b7ba2c634499d35866ceba7a9e2b8a70bc517c706956a7")


@pytest.mark.parametrize("change", [
    lambda m: setattr(m.candidate.artifact, "content_hash", "sha256:" + "99" * 32),
    lambda m: setattr(m.candidate.artifact, "id", "other"),
    lambda m: setattr(m.baseline.producer, "params_hash", "sha256:" + "98" * 32),
    lambda m: setattr(m.evaluator, "image_digest", "sha256:" + "97" * 32),
    lambda m: setattr(m.test_set, "artifact_id", "h2"),
    lambda m: setattr(m.test_set, "content_hash", "sha256:" + "46" * 32),
    lambda m: setattr(m.test_set.producer, "node_key", "gold_test"),
    lambda m: setattr(m.test_set.producer, "run_id", "run-2"),
    lambda m: setattr(m.test_set, "producer", None),
    lambda m: setattr(m.metric, "name", "all_holdout_mse"),
    lambda m: setattr(m.metric, "higher_better", True),
    lambda m: setattr(m.decision, "absolute_limit", 0.21),
    lambda m: setattr(m.decision, "relative_margin", 0.0),
    lambda m: setattr(m.decision, "min_support", 199),
    lambda m: setattr(m.uncertainty, "resamples", 201),
    lambda m: setattr(m.retry, "infrastructure_max", 3),
    lambda m: setattr(m, "protocol_version", "2"),
    lambda m: setattr(m, "per_example_file", "rows.csv"),
])
def test_every_frozen_identity_changes_the_hash(change):
    m = manifest()
    change(m)
    assert evidence_hash(m) != evidence_hash(manifest())


def test_seed_is_the_first_64_bits_of_the_hash():
    assert seed_from("sha256:" + "0123456789abcdef" + "0" * 48) == 0x0123456789ABCDEF
    with pytest.raises(ValueError):
        seed_from("sha256:abc")


def test_bound_level_is_a_bonferroni_split():
    assert bound_level(0.95) == pytest.approx(0.975)
    assert bound_level(0.9, criteria=3) == pytest.approx(1 - 0.1 / 3)
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            bound_level(bad)


# ---- the paired bootstrap -------------------------------------------------------------------------


def test_bootstrap_is_deterministic_for_a_seed():
    cand, base = canary_losses(300, slope=2.0, intercept=1.0, seed=1), canary_losses(
        300, slope=1.8, intercept=0.9, seed=1)
    a = paired_bootstrap(cand, base, resamples=300, level=0.975, seed=7)
    b = paired_bootstrap(cand, base, resamples=300, level=0.975, seed=7)
    c = paired_bootstrap(cand, base, resamples=300, level=0.975, seed=8)
    assert a == b
    assert a.candidate.upper != c.candidate.upper


M64 = (1 << 64) - 1


def spec_stream(seed: int, start: int, count: int) -> list[int]:
    """spec/14's resampling stream written out independently: SplitMix64 outputs start..start+count-1."""
    out = []
    for j in range(start, start + count):
        z = (seed + (j + 1) * 0x9E3779B97F4A7C15) & M64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        out.append(z ^ (z >> 31))
    return out


def test_the_stream_is_splitmix64():
    """Published first outputs of SplitMix64 from seed 0 (Vigna's splitmix64.c)."""
    assert spec_stream(0, 0, 3) == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


@pytest.mark.parametrize("seed,n,start,count", [
    (0, 7, 0, 50), (12345, 1, 3, 20), (M64, 2**32 - 1, 10**9, 64), (7, 1_000_000, 5 * 10**6, 300),
    (2**63, 2, 2**40, 16)])
def test_indices_are_the_spec_streams(seed, n, start, count):
    """Index j is floor(x_j * n / 2**64), exactly, at any offset (the stream is counter-based)."""
    got = acc._resample_indices(seed, start, count, n).tolist()
    assert got == [(x * n) >> 64 for x in spec_stream(seed, start, count)]
    assert all(0 <= i < n for i in got)


@pytest.mark.parametrize("resamples", [40, 50])  # 0.975*40 = 39 exactly; 0.975*50 = 48.75
def test_bootstrap_known_answer(resamples):
    """Replicate r uses draws r*n .. r*n + n - 1; k = ceil(level*B); means over the SAME indices."""
    cand = [0.31, 1.7, 2.23, 3.9, 4.15, 5.6, 7.37]
    base = [1.0, 1.25, 0.5, 2.0, 1.1, 3.3, 0.9]
    s = paired_bootstrap(cand, base, resamples=resamples, level=0.975, seed=12345)
    assert (s.n, s.level, s.resamples, s.seed) == (7, 0.975, resamples, 12345)
    assert s.candidate.mean == math.fsum(cand) / 7
    resampled_c, resampled_d = [], []
    for r in range(resamples):
        idx = [(x * 7) >> 64 for x in spec_stream(12345, r * 7, 7)]
        resampled_c.append(math.fsum(cand[i] for i in idx) / 7)
        resampled_d.append(math.fsum(cand[i] - base[i] for i in idx) / 7)
    k = math.ceil(0.975 * resamples)
    oc, od = sorted(resampled_c), sorted(resampled_d)
    assert len({oc[resamples - k - 1], oc[resamples - k], oc[k - 2], oc[k - 1]}) == 4  # discriminating
    # Summation order is the implementation's (spec/14), so equal up to rounding, not bit for bit.
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)  # noqa: E731
    assert close(s.candidate.lower, oc[resamples - k]) and close(s.candidate.upper, oc[k - 1])
    assert close(s.difference.lower, od[resamples - k]) and close(s.difference.upper, od[k - 1])


@pytest.mark.parametrize("batch", [1, 7, 64, 300])
def test_the_batch_size_never_changes_the_answer(monkeypatch, batch):
    cand = canary_losses(50, slope=2.0, intercept=1.0, seed=4)
    base = canary_losses(50, slope=1.7, intercept=0.9, seed=4)
    whole = paired_bootstrap(cand, base, resamples=37, level=0.975, seed=99)
    monkeypatch.setattr(acc, "_BATCH_DRAWS", batch)
    assert paired_bootstrap(cand, base, resamples=37, level=0.975, seed=99) == whole


def test_the_record_needs_no_numpy_but_the_bootstrap_says_so():
    """Verifiers judge and verify records with no numpy installed; only the bootstrap needs it."""
    import subprocess
    import sys
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "from hyades_evidence import acceptance as a\n"
        "assert a.verify(a.parse_record(%r)) == []\n"
        "try:\n"
        "    a.paired_bootstrap([1.0], [1.0], resamples=1, level=0.975, seed=1)\n"
        "except ImportError as e:\n"
        "    assert 'hyades-evidence[bootstrap]' in str(e)\n"
        "else:\n"
        "    raise SystemExit('bootstrap ran without numpy')\n"
    ) % (record().to_manifest(),)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=pathlib.Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr


def test_bootstrap_bounds_bracket_the_means():
    cand = canary_losses(250, slope=1.9, intercept=1.0, seed=3)
    base = canary_losses(250, slope=1.5, intercept=0.8, seed=3)
    s = paired_bootstrap(cand, base, resamples=500, level=0.975, seed=1)
    for b in (s.candidate, s.baseline, s.difference):
        assert b.lower <= b.mean <= b.upper
    assert s.candidate.mean == pytest.approx(sum(cand) / 250)
    assert s.difference.mean == pytest.approx(sum(cand) / 250 - sum(base) / 250)


def test_bootstrap_is_paired():
    """A constant per-example shift has no uncertainty when paired (unpaired it would be wide)."""
    cand = canary_losses(200, slope=2.0, intercept=1.0, seed=5)
    s = paired_bootstrap(cand, [c + 0.25 for c in cand], resamples=200, level=0.975, seed=2)
    assert s.difference.lower == pytest.approx(-0.25) and s.difference.upper == pytest.approx(-0.25)
    assert s.candidate.upper - s.candidate.lower > 0


class _Huge:
    """Claims 2**32 examples without holding them: the size check must come first."""

    def __len__(self):
        return 2**32


@pytest.mark.parametrize("cand,base,kw,why", [
    ([], [], {}, "no examples"),
    ([1.0, 2.0], [1.0], {}, "one value per example"),
    ([1.0, 2.0], [1.0, 1.0, 1.0], {}, "one value per example"),
    ([1.0, float("nan")], [1.0, 1.0], {}, "must be finite"),
    ([1.0, 2.0], [1.0, float("inf")], {}, "must be finite"),
    ([1.0, 2.0], [1.0, 1.0], {"resamples": 0}, "resamples must be positive"),
    ([1.0, 2.0], [1.0, 1.0], {"level": 0.5}, r"level in \(0.5, 1\)"),
    ([1.0, 2.0], [1.0, 1.0], {"level": 1.0}, r"level in \(0.5, 1\)"),
    ([1.0, 2.0], [1.0, 1.0], {"seed": -1}, "unsigned 64-bit"),
    ([1.0, 2.0], [1.0, 1.0], {"seed": 2**64}, "unsigned 64-bit"),
    ([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0], {}, "flat sequences"),
    (_Huge(), _Huge(), {}, r"2\*\*32"),
])
def test_bootstrap_refuses_what_it_cannot_judge(cand, base, kw, why):
    """Each refusal names its own reason, so a skipped check cannot hide behind a later one."""
    with pytest.raises(ValueError, match=why):
        paired_bootstrap(cand, base, **{"resamples": 10, "level": 0.975, "seed": 1, **kw})


# ---- the decision rule (positive and negative fixtures) -----------------------------------------


def test_canary_candidate_passes_weak_fails_small_set_is_insufficient():
    m = manifest()
    good = canary_losses(400, slope=1.99, intercept=1.0, seed=11)       # lr 0.1436 analogue
    base = canary_losses(400, slope=1.4, intercept=0.85, seed=11)       # lr 0.05 analogue
    weak = canary_losses(400, slope=0.13, intercept=0.16, seed=11)      # lr 0.002 analogue
    assert decide(m, clean(), stats_for(m, good, base))[0] is Verdict.PASS
    verdict, reasons = decide(m, clean(), stats_for(m, weak, base))
    assert verdict is Verdict.FAIL and reasons == ["absolute_limit_exceeded", "relative_margin_exceeded"]
    small = stats_for(m, good[:40], base[:40])
    assert decide(m, clean(), small) == (Verdict.INSUFFICIENT_EVIDENCE, ["support_below_minimum"])


def test_pass_needs_both_bounds_within_both_limits():
    m = manifest()
    assert decide(m, clean(), fixed(m, cand=(0.10, 0.12, 0.2), diff=(-0.05, -0.02, 0.01))) == (
        Verdict.PASS, ["absolute_limit_met", "relative_margin_met"])  # equality is within


def test_fail_on_the_absolute_limit():
    m = manifest()
    assert decide(m, clean(), fixed(m, cand=(0.21, 0.3, 0.4), diff=(-0.05, -0.02, 0.0))) == (
        Verdict.FAIL, ["absolute_limit_exceeded"])


def test_fail_on_the_relative_margin():
    m = manifest()
    assert decide(m, clean(), fixed(m, cand=(0.05, 0.08, 0.1), diff=(0.02, 0.03, 0.04))) == (
        Verdict.FAIL, ["relative_margin_exceeded"])


@pytest.mark.parametrize("cand,diff", [
    ((0.15, 0.19, 0.25), (-0.05, -0.02, 0.0)),    # candidate straddles the absolute limit
    ((0.18, 0.21, 0.26), (-0.05, -0.02, 0.0)),    # ...even with its mean past it
    ((0.05, 0.08, 0.1), (-0.01, 0.005, 0.02)),    # difference straddles the margin
    ((0.10, 0.12, 0.20), (0.01, 0.02, 0.03)),     # lower == margin is not past it
])
def test_a_bound_straddling_a_limit_is_inconclusive(cand, diff):
    m = manifest()
    assert decide(m, clean(), fixed(m, cand=cand, diff=diff)) == (
        Verdict.INSUFFICIENT_EVIDENCE, ["inconclusive"])


def test_higher_better_flips_the_bad_side():
    m = manifest(metric=Metric("holdout_accuracy", higher_better=True),
                 decision=DecisionRule(200, 0.8, 0.01, 0.95))
    assert decide(m, clean(), fixed(m, cand=(0.85, 0.9, 0.95), diff=(-0.01, 0.02, 0.05)))[0] is Verdict.PASS
    assert decide(m, clean(), fixed(m, cand=(0.6, 0.7, 0.79), diff=(-0.01, 0.0, 0.01))) == (
        Verdict.FAIL, ["absolute_limit_exceeded"])
    assert decide(m, clean(), fixed(m, cand=(0.85, 0.9, 0.95), diff=(-0.05, -0.03, -0.02))) == (
        Verdict.FAIL, ["relative_margin_exceeded"])
    assert decide(m, clean(), fixed(m, cand=(0.75, 0.82, 0.9), diff=(0.0, 0.01, 0.02))) == (
        Verdict.INSUFFICIENT_EVIDENCE, ["inconclusive"])


def test_too_few_examples_never_pass():
    m = manifest()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05), n=199)
    assert decide(m, clean(), s) == (Verdict.INSUFFICIENT_EVIDENCE, ["support_below_minimum"])


@pytest.mark.parametrize("evidence,reason", [
    (clean(identities_match=False), "identities_changed"),
    (clean(isolation=Isolation()), "test_data_not_hidden_at_run"),
    (Evidence(identities_match=True), "test_data_not_hidden_at_run"),  # isolation defaults to none
    (clean(isolation=hidden(node_key="fit_baseline")), "test_data_not_hidden_at_run"),
    (clean(isolation=hidden(run_id="run-2")), "test_data_not_hidden_at_run"),
    (clean(isolation=hidden(scope="")), "test_data_not_hidden_at_run"),
    (clean(isolation=hidden(scope="app")), "test_data_not_hidden_at_run"),
    (clean(isolation=hidden(executions=())), "test_data_not_hidden_at_run"),
])
def test_unfit_evidence_never_passes(evidence, reason):
    m = manifest()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    assert decide(m, evidence, s) == (Verdict.INSUFFICIENT_EVIDENCE, [reason])


def test_the_candidates_node_must_be_among_the_hidden():
    """Any entry for the candidate's node and run counts; entries for other nodes do not matter."""
    m = manifest()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    both = Isolation(hidden(node_key="fit_baseline").hidden_from + hidden().hidden_from)
    assert decide(m, clean(isolation=both), s)[0] is Verdict.PASS
    one_execution = hidden(executions=("job-9",))
    assert decide(m, clean(isolation=one_execution), s)[0] is Verdict.PASS


def test_a_candidate_without_a_producing_node_is_never_hidden():
    """An empty producer must not match an equally empty isolation entry."""
    m = manifest()
    m.candidate.producer = Producer()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    for isolation in (hidden(node_key="", run_id=""), hidden(node_key=""), hidden(run_id="")):
        assert decide(m, clean(isolation=isolation), s) == (
            Verdict.INSUFFICIENT_EVIDENCE, ["test_data_not_hidden_at_run"])
    for producer, isolation in ((Producer(node_key="fit_candidate"), hidden(run_id="")),
                                (Producer(run_id="run-1"), hidden(node_key=""))):
        m = manifest()
        m.candidate.producer = producer
        s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
        assert decide(m, clean(isolation=isolation), s) == (
            Verdict.INSUFFICIENT_EVIDENCE, ["test_data_not_hidden_at_run"]), producer


def test_every_unfit_reason_is_reported():
    m = manifest()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05), n=10, reported=0.5)
    verdict, reasons = decide(m, Evidence(identities_match=False), s)
    assert verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert reasons == ["identities_changed", "test_data_not_hidden_at_run",
                       "support_below_minimum", "metric_disagrees"]
    assert decide(m, Evidence(identities_match=True), None) == (
        Verdict.INSUFFICIENT_EVIDENCE, ["test_data_not_hidden_at_run", "statistics_unavailable"])


def test_missing_statistics_are_insufficient():
    m = manifest()
    assert decide(m, clean(), None) == (Verdict.INSUFFICIENT_EVIDENCE, ["statistics_unavailable"])
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    errored = clean(statistics_error="per_example_missing")
    assert decide(m, errored, s) == (Verdict.INSUFFICIENT_EVIDENCE, ["statistics_unavailable"])


def test_non_finite_statistics_are_insufficient():
    m = manifest()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    s.difference = Bounds(float("nan"), -0.2, -0.05)
    assert decide(m, clean(), s) == (Verdict.INSUFFICIENT_EVIDENCE, ["statistics_nonfinite"])
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05), reported=float("inf"))
    assert decide(m, clean(), s) == (Verdict.INSUFFICIENT_EVIDENCE, ["statistics_nonfinite"])


@pytest.mark.parametrize("tamper", [
    lambda s: setattr(s, "level", 0.95),
    lambda s: setattr(s, "resamples", 201),
    lambda s: setattr(s, "seed", s.seed + 1),
    lambda s: setattr(s, "candidate", Bounds(0.02, 0.03, 0.01)),
    lambda s: setattr(s, "baseline", Bounds(0.2, 0.3, 0.25)),
    lambda s: setattr(s, "difference", Bounds(-0.1, -0.05, -0.2)),
])
def test_statistics_not_computed_for_this_manifest_are_insufficient(tamper):
    m = manifest()
    s = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    tamper(s)
    assert decide(m, clean(), s) == (Verdict.INSUFFICIENT_EVIDENCE, ["statistics_inconsistent"])


def test_the_evaluators_own_metric_must_agree_with_its_rows():
    m = manifest()
    agree = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05), reported=0.02 * (1 + 1e-9))
    assert decide(m, clean(), agree)[0] is Verdict.PASS
    disagree = fixed(m, cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05), reported=0.021)
    assert decide(m, clean(), disagree) == (Verdict.INSUFFICIENT_EVIDENCE, ["metric_disagrees"])


# ---- the record: judge, round trip, verify ---------------------------------------------------------


def record() -> AcceptanceRecord:
    m = manifest()
    s = stats_for(m, canary_losses(400, slope=1.99, intercept=1.0, seed=11),
                  canary_losses(400, slope=1.4, intercept=0.85, seed=11))
    s.reported_metric = s.candidate.mean
    return judge(m, clean(), s, attempt=Attempt(1, "prun", "evaluate", "crun"),
                 limitations=[acc.TEST_DATA_LIMITATION, "synthetic regression only"],
                 cost=Cost("cpu_seconds", 9.1, "settled"), decided_at="2026-10-21T00:00:10Z")


def test_judge_takes_the_verdict_from_the_rule_only():
    rec = record()
    assert rec.verdict is Verdict.PASS and rec.reasons == ["absolute_limit_met", "relative_margin_met"]
    assert rec.evidence_hash == evidence_hash(rec.manifest)
    with pytest.raises(TypeError):
        judge(manifest(), clean(), None, verdict=Verdict.PASS)


def test_record_round_trips_byte_equal():
    doc = record().to_manifest()
    again = parse_record(json.loads(json.dumps(doc))).to_manifest()
    assert canonical_bytes(again) == canonical_bytes(doc)
    assert parse_acceptance_manifest(doc["manifest"]) == record().manifest


def test_unset_messages_are_omitted_and_undecided_is_unspecified():
    rec = AcceptanceRecord(manifest=manifest(), evidence=clean())
    doc = rec.to_manifest()
    assert "statistics" not in doc and "cost" not in doc
    assert doc["verdict"] == "VERDICT_UNSPECIFIED" and doc["decided_at"] == ""
    assert parse_record(doc).verdict is None
    s = fixed(manifest(), cand=(0.01, 0.02, 0.03), diff=(-0.2, -0.1, -0.05))
    assert "reported_metric" not in s.to_manifest()


@pytest.mark.parametrize("drop", ["evidence", "manifest", "evidence_hash"])
def test_parse_refuses_a_record_missing_a_required_field(drop):
    doc = record().to_manifest()
    del doc[drop]
    with pytest.raises(ValueError):
        parse_record(doc)


def test_parse_refuses_an_unknown_verdict():
    doc = record().to_manifest()
    doc["verdict"] = "MAYBE"
    with pytest.raises(ValueError):
        parse_record(doc)


def test_a_judged_record_verifies():
    assert verify(record()) == []
    assert verify(parse_record(record().to_manifest())) == []


@pytest.mark.parametrize("tamper,problem", [
    (lambda r: setattr(r, "verdict", Verdict.FAIL), "verdict FAIL is not the rule's PASS"),
    (lambda r: setattr(r, "reasons", ["absolute_limit_met"]), "reasons"),
    (lambda r: setattr(r, "evidence_hash", H), "evidence_hash does not match"),
    (lambda r: setattr(r.manifest.decision, "absolute_limit", 0.5), "evidence_hash does not match"),
    (lambda r: setattr(r.evidence, "statistics_error", "per_example_missing"),
     "statistics present beside a statistics_error"),
    (lambda r: setattr(r, "reasons", r.reasons + ["vibes"]), "unregistered reasons"),
    (lambda r: setattr(r.evidence, "isolation", Isolation()), "verdict PASS is not the rule's"),
    (lambda r: setattr(r.evidence.isolation.hidden_from[0], "node_key", "fit_baseline"),
     "verdict PASS is not the rule's"),
    (lambda r: setattr(r, "limitations", ["synthetic regression only"]),
     "limitations lack the standard test-data limitation"),
    (lambda r: setattr(r, "limitations", [acc.TEST_DATA_LIMITATION.rstrip(".")]),
     "limitations lack the standard test-data limitation"),
])
def test_verify_catches_a_tampered_record(tamper, problem):
    rec = record()
    tamper(rec)
    assert any(problem in p for p in verify(rec)), verify(rec)


def test_an_undecided_record_needs_the_limitation_too():
    rec = AcceptanceRecord(manifest=manifest(), evidence=clean(statistics_error="evaluation_failed"))
    assert verify(rec) == ["limitations lack the standard test-data limitation"]
    rec.limitations = [acc.TEST_DATA_LIMITATION]
    assert verify(rec) == []


# ---- the test set and the isolation evidence (contract C1) ----------------------------------------


def test_the_limitation_is_the_contracts_text():
    assert acc.TEST_DATA_LIMITATION == (
        "Test data was hidden from the training node's sandbox, authoring session and data tools. "
        "Other nodes and the shared Architect could read it, so knowledge can still reach the "
        "trainer through briefs or feedback.")


def test_reason_codes():
    assert acc.TEST_DATA_NOT_HIDDEN_AT_RUN == "test_data_not_hidden_at_run"
    assert acc.REASONS == {
        "support_below_minimum", "statistics_unavailable", "statistics_nonfinite",
        "statistics_inconsistent", "metric_disagrees", "identities_changed",
        "test_data_not_hidden_at_run", "attestation_insufficient", "inconclusive",
        "absolute_limit_met", "absolute_limit_exceeded", "relative_margin_met",
        "relative_margin_exceeded"}
    assert not any("protected" in r for r in acc.REASONS)


def test_the_sealed_root_fields_are_gone():
    """C1 drops the protected set, the release, the ledger and the origin."""
    for name in ("ProtectedSet", "PROTECTED_SET_TOUCHED", "PROTECTED_SOURCE_READABLE"):
        assert not hasattr(acc, name), name
    assert [f.name for f in dataclasses.fields(Evidence)] == [
        "identities_match", "statistics_error", "prior_verdicts_for_protocol", "isolation",
        "observed_attestation"]
    assert "released_at" not in [f.name for f in dataclasses.fields(Attempt)]
    assert "protected_data" not in [f.name for f in dataclasses.fields(AcceptanceManifest)]
    doc = json.dumps(record().to_manifest())
    for word in ("protected", "released_at", "untouched", "role"):
        assert word not in doc, word


def test_test_set_canonical_form():
    d = manifest().to_manifest()
    assert list(d)[5] == "test_set"
    assert d["test_set"] == {"artifact_id": "h1", "content_hash": "sha256:" + "44" * 32,
                             "producer": {"run_id": "run-1", "node_key": "silver_test"}}
    pinned = manifest(test_set=TestSet("h9", "sha256:" + "45" * 32)).to_manifest()
    assert pinned["test_set"] == {"artifact_id": "h9", "content_hash": "sha256:" + "45" * 32}
    assert parse_acceptance_manifest(pinned).test_set == TestSet("h9", "sha256:" + "45" * 32, None)
    pinned["test_set"]["producer"] = None  # an explicit null parses as no producer
    assert parse_acceptance_manifest(pinned).test_set.producer is None
    assert parse_acceptance_manifest(d).test_set == manifest().test_set


def test_isolation_canonical_form():
    e = clean().to_manifest()
    assert e["isolation"] == {"hidden_from": [{"node_key": "fit_candidate", "run_id": "run-1",
                                               "executions": ["job-1", "job-2"], "scope": "inputs"}]}
    assert Evidence(identities_match=True).to_manifest()["isolation"] == {"hidden_from": []}
    assert parse_isolation(e["isolation"]) == hidden()
    assert parse_isolation(None) == Isolation() and parse_isolation({}) == Isolation()
    assert acc.SCOPE_INPUTS == "inputs" and HiddenFrom("t", "r").scope == "inputs"


def test_a_parsed_entry_without_a_scope_is_not_hidden():
    """A missing scope parses as "" (never as "inputs"), so it cannot pass the isolation check."""
    doc = record().to_manifest()
    del doc["evidence"]["isolation"]["hidden_from"][0]["scope"]
    rec = parse_record(doc)
    assert rec.evidence.isolation.hidden_from[0].scope == ""
    assert decide(rec.manifest, rec.evidence, rec.statistics)[1] == ["test_data_not_hidden_at_run"]


def test_a_record_without_isolation_parses_as_not_hidden():
    doc = record().to_manifest()
    del doc["evidence"]["isolation"]
    rec = parse_record(doc)
    assert rec.evidence.isolation == Isolation()
    assert verify(rec) == ["verdict PASS is not the rule's INSUFFICIENT_EVIDENCE"]


@pytest.mark.parametrize("path", [("manifest", "test_set"), ("manifest", "test_set", "artifact_id"),
                                  ("evidence", "isolation", "hidden_from", 0, "node_key"),
                                  ("evidence", "isolation", "hidden_from", 0, "run_id")])
def test_parse_refuses_a_missing_test_set_or_isolation_key(path):
    doc = record().to_manifest()
    parent = doc
    for key in path[:-1]:
        parent = parent[key]
    del parent[path[-1]]
    with pytest.raises(ValueError):
        parse_record(doc)


def test_test_set_classes_are_not_collected_by_pytest():
    assert TestSet.__test__ is False and TestSetProducer.__test__ is False


def test_verify_round_trip_with_a_test_set_and_isolation():
    """Build a record with a TestSet and Isolation, hash it, judge it, ship it as JSON and verify it."""
    import hashlib

    m = manifest()
    digest = evidence_hash(m)
    assert digest == "sha256:" + hashlib.sha256(canonical_bytes(m.to_manifest())).hexdigest()
    s = stats_for(m, canary_losses(400, slope=1.99, intercept=1.0, seed=11),
                  canary_losses(400, slope=1.4, intercept=0.85, seed=11))
    isolation = Isolation([HiddenFrom("fit_candidate", "run-1", ["job-a", "job-b", "job-c"]),
                           HiddenFrom("fit_baseline", "run-1", ["job-d"])])
    rec = judge(m, Evidence(identities_match=True, isolation=isolation), s,
                attempt=Attempt(1, "run-1", "evaluate", "job-e"),
                limitations=[acc.TEST_DATA_LIMITATION], decided_at="2026-10-24T00:00:00Z")
    assert rec.evidence_hash == digest and rec.verdict is Verdict.PASS
    assert verify(rec) == []
    wire = json.loads(canonical_bytes(rec.to_manifest()).decode("utf-8"))
    back = parse_record(wire)
    assert back == rec
    assert verify(back) == []
    assert canonical_bytes(back.to_manifest()) == canonical_bytes(rec.to_manifest())
    assert evidence_hash(back.manifest) == digest
    # the same record with the candidate's node not hidden is judged insufficient, and verify knows
    wire["evidence"]["isolation"]["hidden_from"] = wire["evidence"]["isolation"]["hidden_from"][1:]
    assert verify(parse_record(wire)) == ["verdict PASS is not the rule's INSUFFICIENT_EVIDENCE"]
    rejudged = judge(m, parse_record(wire).evidence, s, limitations=[acc.TEST_DATA_LIMITATION])
    assert (rejudged.verdict, rejudged.reasons) == (Verdict.INSUFFICIENT_EVIDENCE,
                                                    ["test_data_not_hidden_at_run"])
    assert verify(rejudged) == []


# ---- hyades-evidence extensions: legacy csdp_version, BomRef, attestation gating -----------------


def test_legacy_csdp_version_record_parses_and_hash_is_unchanged():
    m = manifest()
    h = evidence_hash(m)
    rec = record()
    doc = rec.to_manifest()
    assert doc["schema_version"] == "1.0"
    assert "csdp_version" not in doc
    # Simulate a historical stored CSDP record carrying csdp_version instead of schema_version
    legacy_doc = dict(doc)
    legacy_doc.pop("schema_version")
    legacy_doc["csdp_version"] = "0.1"
    parsed = parse_record(legacy_doc)
    assert parsed.schema_version == "0.1"
    assert parsed.evidence_hash == h
    assert verify(parsed) == []


def test_required_attestation_blocks_weak_or_unattested_evidence():
    from hyades_evidence.acceptance import ATTESTATION_INSUFFICIENT, BomRef
    from hyades_evidence.proof import AttestationLevel

    m = manifest()
    m.bom_ref = BomRef(run_id="run-1", bom_digest="sha256:bom1")
    m.data_profile_ref = "perc:sha256:prof1"
    m.required_attestation = AttestationLevel.PLATFORM_ATTESTED
    s = fixed(m, cand=(0.002, 0.003, 0.004), diff=(-0.05, -0.04, -0.03))
    # Weak (self_attested) or missing observed_attestation refuses PASS
    ev_weak = Evidence(identities_match=True, isolation=hidden(), observed_attestation=AttestationLevel.SELF_ATTESTED)
    v, reasons = decide(m, ev_weak, s)
    assert v is Verdict.INSUFFICIENT_EVIDENCE
    assert ATTESTATION_INSUFFICIENT in reasons

    ev_none = Evidence(identities_match=True, isolation=hidden(), observed_attestation=None)
    v2, reasons2 = decide(m, ev_none, s)
    assert v2 is Verdict.INSUFFICIENT_EVIDENCE
    assert ATTESTATION_INSUFFICIENT in reasons2

    # Platform attested passes and round-trips cleanly
    ev_ok = Evidence(identities_match=True, isolation=hidden(), observed_attestation=AttestationLevel.PLATFORM_ATTESTED)
    rec = judge(m, ev_ok, s, limitations=[acc.TEST_DATA_LIMITATION])
    assert rec.verdict is Verdict.PASS
    assert verify(rec) == []
    parsed = parse_record(rec.to_manifest())
    assert parsed.manifest.bom_ref == BomRef(run_id="run-1", bom_digest="sha256:bom1")
    assert parsed.manifest.data_profile_ref == "perc:sha256:prof1"
    assert parsed.manifest.required_attestation is AttestationLevel.PLATFORM_ATTESTED
    assert parsed.evidence.observed_attestation is AttestationLevel.PLATFORM_ATTESTED
    assert verify(parsed) == []

