"""Unit tests for pure-stdlib deterministic tolerance comparison and multi-sample agreement."""
from __future__ import annotations

import math

import pytest

from blz_evidence import (
    DEFAULT_REL_TOL,
    SampleOutcome,
    check_multi_sample_agreement,
    compare_numeric_records,
    compare_tabular_text,
)


def test_compare_numeric_records_accepts_floats_within_tolerance_and_exact_ints():
    base = {"rmse": 0.4200, "rows": 1000, "status": "ok", "nested": {"flag": True, "score": 10.0}}
    cand = {"rmse": 0.4215, "rows": 1000, "status": "ok", "nested": {"flag": True, "score": 10.02}}

    res = compare_numeric_records(base, cand, rel_tol=DEFAULT_REL_TOL)
    assert res.within_tolerance is True
    assert res.checked_keys == 5
    assert res.max_diff_key == "rmse"
    assert res.max_rel_diff is not None and res.max_rel_diff < DEFAULT_REL_TOL


def test_compare_numeric_records_rejects_discrete_integer_and_bool_drift():
    # Discrete integers (counts, IDs) must match exactly even when numerically within 0.5%
    res_int = compare_numeric_records({"count": 400}, {"count": 401}, rel_tol=0.01)
    assert res_int.within_tolerance is False
    assert "integer mismatch" in res_int.reason

    # Booleans are never coerced to 0/1 ints or floats
    res_bool = compare_numeric_records({"ok": True}, {"ok": 1}, rel_tol=0.01)
    assert res_bool.within_tolerance is False
    assert "boolean mismatch" in res_bool.reason

    res_bool_float = compare_numeric_records({"ok": False}, {"ok": 0.0}, rel_tol=0.01)
    assert res_bool_float.within_tolerance is False


def test_compare_numeric_records_fails_closed_on_nan_inf_and_structure_drift():
    assert compare_numeric_records({"a": float("nan")}, {"a": float("nan")}).within_tolerance is False
    assert compare_numeric_records({"a": float("inf")}, {"a": float("inf")}).within_tolerance is False

    res_diff = compare_numeric_records({"a": 1.0, "b": 2.0}, {"a": 1.0})
    assert res_diff.within_tolerance is False
    assert "missing keys" in res_diff.reason

    res_exceed = compare_numeric_records({"a": 1.0}, {"a": 1.02}, rel_tol=0.005)
    assert res_exceed.within_tolerance is False
    assert res_exceed.max_diff_key == "a"
    assert res_exceed.max_rel_diff is not None and res_exceed.max_rel_diff > 0.005


def test_compare_numeric_records_validates_tolerances_strictly():
    for bad in (-0.01, float("nan"), float("inf"), True, "0.01"):
        with pytest.raises(ValueError, match="rel_tol"):
            compare_numeric_records({"a": 1.0}, {"a": 1.0}, rel_tol=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="abs_tol"):
            compare_numeric_records({"a": 1.0}, {"a": 1.0}, abs_tol=bad)  # type: ignore[arg-type]


def test_compare_tabular_text_supports_byte_identical_json_csv_and_tsv():
    assert compare_tabular_text("raw-text", "raw-text").within_tolerance is True
    assert compare_tabular_text("raw-a", "raw-b").within_tolerance is False

    # JSON within tolerance
    j1 = '{"score": 0.8500, "count": 50}'
    j2 = '{"score": 0.8520, "count": 50}'
    assert compare_tabular_text(j1, j2, format="json").within_tolerance is True

    # CSV within tolerance vs discrete ID mismatch
    csv1 = "id,score\n100,0.500\n101,0.750\n"
    csv2 = "id,score\n100,0.501\n101,0.751\n"
    csv3 = "id,score\n100,0.501\n102,0.751\n"
    assert compare_tabular_text(csv1, csv2, format="csv").within_tolerance is True
    assert compare_tabular_text(csv1, csv3, format="csv").within_tolerance is False

    # TSV within tolerance
    tsv1 = "metric\tvalue\nauc\t0.910\n"
    tsv2 = "metric\tvalue\nauc\t0.912\n"
    assert compare_tabular_text(tsv1, tsv2, format="tsv").within_tolerance is True

    # Invalid format fails closed
    with pytest.raises(ValueError, match="unsupported format"):
        compare_tabular_text(j1, j2, format="xml")


def test_check_multi_sample_agreement_confirms_independent_samples():
    s0 = SampleOutcome(sample_index=0, seed=101, verdict="better", node_draws={"load": 1001, "score": 2001})
    s1 = SampleOutcome(sample_index=1, seed=102, verdict="better", node_draws={"load": 1002, "score": 2002})

    res = check_multi_sample_agreement([s0, s1])
    assert res.agreed is True
    assert res.verdict == "better"
    assert res.sample_count == 2
    assert res.distinct_seeds == 2


def test_check_multi_sample_agreement_flags_unstable_and_non_independent_draws():
    # Disagreeing comparable verdicts -> unstable
    s0 = SampleOutcome(sample_index=0, seed=101, verdict="better", node_draws={"load": 1})
    s1 = SampleOutcome(sample_index=1, seed=102, verdict="worse", node_draws={"load": 2})
    unstable = check_multi_sample_agreement([s0, s1])
    assert unstable.agreed is False
    assert unstable.verdict == "unstable"

    # Identical root seed -> not_judged
    same_seed = check_multi_sample_agreement([
        SampleOutcome(sample_index=0, seed=7, verdict="same_outputs", node_draws={"load": 1}),
        SampleOutcome(sample_index=1, seed=7, verdict="same_outputs", node_draws={"load": 2}),
    ])
    assert same_seed.agreed is False
    assert same_seed.verdict == "not_judged"

    # Fixed effective draw on one node -> not_judged
    fixed_draw = check_multi_sample_agreement([
        SampleOutcome(sample_index=0, seed=7, verdict="same_outputs", node_draws={"load": 42}),
        SampleOutcome(sample_index=1, seed=8, verdict="same_outputs", node_draws={"load": 42}),
    ])
    assert fixed_draw.agreed is False
    assert fixed_draw.verdict == "not_judged"

    # Missing draw (None) -> not_judged
    missing_draw = check_multi_sample_agreement([
        SampleOutcome(sample_index=0, seed=7, verdict="same_outputs", node_draws={"load": None}),
        SampleOutcome(sample_index=1, seed=8, verdict="same_outputs", node_draws={"load": 2}),
    ])
    assert missing_draw.agreed is False
    assert missing_draw.verdict == "not_judged"

    # Single sample -> not_judged
    single = check_multi_sample_agreement([s0])
    assert single.agreed is False
    assert single.verdict == "not_judged"

    # Non-comparable terminal verdict (failed) is preserved
    failed = check_multi_sample_agreement([
        SampleOutcome(sample_index=0, seed=1, verdict="better", node_draws={"load": 1}),
        SampleOutcome(sample_index=1, seed=2, verdict="failed", node_draws={"load": 2}),
    ])
    assert failed.agreed is False
    assert failed.verdict == "failed"


def test_sample_outcome_rejects_bool_seeds_and_invalid_inputs():
    with pytest.raises(ValueError, match="seed"):
        SampleOutcome(sample_index=0, seed=True, verdict="better", node_draws={"load": 1})
    with pytest.raises(ValueError, match="node_draws"):
        SampleOutcome(sample_index=0, seed=1, verdict="better", node_draws={"load": True})
    with pytest.raises(ValueError, match="sample_index"):
        SampleOutcome(sample_index=False, seed=1, verdict="better", node_draws={"load": 1})
    with pytest.raises(ValueError, match="min_samples"):
        check_multi_sample_agreement([], min_samples=1)
    assert math.isfinite(DEFAULT_REL_TOL)
