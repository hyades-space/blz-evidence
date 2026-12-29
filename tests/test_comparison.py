"""Unit tests for pure-stdlib deterministic tolerance comparison and multi-sample agreement."""
from __future__ import annotations

from enum import IntEnum
import math

import pytest

from blz_evidence import (
    DEFAULT_REL_TOL,
    SampleOutcome,
    check_multi_sample_agreement,
    compare_numeric_records,
    compare_tabular_text,
)


class _Code(IntEnum):
    A = 400
    B = 401


def test_compare_numeric_records_accepts_floats_within_tolerance_and_exact_ints():
    base = {"rmse": 0.4200, "rows": 1000, "status": "ok", "nested": {"flag": True, "score": 10.0}}
    cand = {"rmse": 0.4215, "rows": 1000, "status": "ok", "nested": {"flag": True, "score": 10.02}}

    res = compare_numeric_records(base, cand, rel_tol=DEFAULT_REL_TOL)
    assert res.within_tolerance is True
    assert res.checked_keys == 5
    assert res.max_diff_key == "rmse"
    assert res.max_rel_diff is not None and res.max_rel_diff < DEFAULT_REL_TOL


def test_compare_numeric_records_rejects_discrete_integer_bool_and_int_float_drift():
    # Discrete integers (counts, IDs) must match exactly even when numerically within 0.5%
    res_int = compare_numeric_records({"count": 400}, {"count": 401}, rel_tol=0.01)
    assert res_int.within_tolerance is False
    assert "integer mismatch" in res_int.reason

    # IntEnum subclasses stay strictly discrete
    res_enum = compare_numeric_records({"code": _Code.A}, {"code": _Code.B}, rel_tol=0.01)
    assert res_enum.within_tolerance is False
    assert "integer mismatch" in res_enum.reason

    # Mixing int and float fails closed (never approximates a discrete int via float tolerance)
    res_mixed = compare_numeric_records({"count": 400}, {"count": 401.0}, rel_tol=0.01)
    assert res_mixed.within_tolerance is False
    assert "type mismatch" in res_mixed.reason

    # Huge ints vs float fail closed cleanly without OverflowError
    res_big = compare_numeric_records({"big": 10**400}, {"big": 1.0}, rel_tol=0.01)
    assert res_big.within_tolerance is False
    assert compare_numeric_records({"big": 10**400}, {"big": 10**400}).within_tolerance is True

    # Extreme finite floats of opposite signs fail closed without overflow
    res_extreme = compare_numeric_records({"x": 1e308}, {"x": -1e308}, rel_tol=0.01)
    assert res_extreme.within_tolerance is False

    # Booleans are never coerced to 0/1 ints or floats
    res_bool = compare_numeric_records({"ok": True}, {"ok": 1}, rel_tol=0.01)
    assert res_bool.within_tolerance is False
    assert "boolean mismatch" in res_bool.reason

    res_bool_float = compare_numeric_records({"ok": False}, {"ok": 0.0}, rel_tol=0.01)
    assert res_bool_float.within_tolerance is False


def test_compare_numeric_records_prevents_structural_key_and_container_collisions():
    # Nested vs dotted key collisions must never pass or shadow fields
    assert compare_numeric_records({"a": {"b": 1.0}, "a.b": 999.0}, {"a.b": 999.0}).within_tolerance is False
    assert compare_numeric_records({"a": {"b": 1.0}}, {"a.b": 1.0}).within_tolerance is False
    assert compare_numeric_records({"a": [1.0]}, {"a[0]": 1.0}).within_tolerance is False
    assert compare_numeric_records({1: 1.0}, {"1": 1.0}).within_tolerance is False
    assert compare_numeric_records({"": {"a": 1.0}}, {"a": 1.0}).within_tolerance is False
    assert compare_numeric_records({"": {}}, {}).within_tolerance is False

    # Tuples recurse structurally and remain distinct from lists
    assert compare_numeric_records({"t": (True,)}, {"t": (1,)}).within_tolerance is False
    assert compare_numeric_records({"t": (False,)}, {"t": (0.0,)}).within_tolerance is False
    assert compare_numeric_records({"t": (float("inf"), 1.0)}, {"t": (float("inf"), 1.0)}).within_tolerance is False
    assert compare_numeric_records({"t": (1.0,)}, {"t": [1.0]}).within_tolerance is False
    assert compare_numeric_records({"t": (1.0, 2)}, {"t": (1.001, 2)}).within_tolerance is True

    # Unordered sets fail closed (never delegate to Python ==)
    assert compare_numeric_records({"s": {True}}, {"s": {1}}).within_tolerance is False
    assert compare_numeric_records({"s": {1}}, {"s": {1}}).within_tolerance is False
    assert compare_numeric_records({"s": frozenset([1])}, {"s": frozenset([1])}).within_tolerance is False

    # Deeply typed mapping keys prevent nested tuple/frozenset/non-finite key bypasses
    assert compare_numeric_records({(True,): 1.0}, {(1,): 1.0}).within_tolerance is False
    assert compare_numeric_records({(1,): 1.0}, {(1.0,): 1.0}).within_tolerance is False
    assert compare_numeric_records({frozenset({True}): 1.0}, {frozenset({1}): 1.0}).within_tolerance is False
    assert compare_numeric_records({float("inf"): 1.0}, {float("inf"): 1.0}).within_tolerance is False
    assert compare_numeric_records({(1, "a"): 1.0}, {(1, "a"): 1.001}).within_tolerance is True

    # Non-allowlisted container/number types fail closed (no open == fallback)
    from array import array
    from collections import UserList, deque
    from decimal import Decimal

    assert compare_numeric_records({"d": deque([True])}, {"d": deque([1])}).within_tolerance is False
    assert compare_numeric_records({"d": deque([float("inf")])}, {"d": deque([float("inf")])}).within_tolerance is False
    assert compare_numeric_records({"u": UserList([True])}, {"u": UserList([1])}).within_tolerance is False
    assert compare_numeric_records({"a": array("d", [float("inf")])}, {"a": array("d", [float("inf")])}).within_tolerance is False
    assert compare_numeric_records({"c": complex(float("inf"), 0)}, {"c": complex(float("inf"), 0)}).within_tolerance is False
    assert compare_numeric_records({"x": Decimal("Infinity")}, {"x": Decimal("Infinity")}).within_tolerance is False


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
    for bad in (-0.01, float("nan"), float("inf"), 10**400, True, "0.01"):
        with pytest.raises(ValueError, match="rel_tol"):
            compare_numeric_records({"a": 1.0}, {"a": 1.0}, rel_tol=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="abs_tol"):
            compare_numeric_records({"a": 1.0}, {"a": 1.0}, abs_tol=bad)  # type: ignore[arg-type]


def test_compare_tabular_text_supports_json_csv_tsv_and_fails_closed_on_edge_cases():
    # Plain unstructured text under auto
    assert compare_tabular_text("raw-text", "raw-text").within_tolerance is True
    assert compare_tabular_text("raw-a", "raw-b").within_tolerance is False

    # JSON within tolerance
    j1 = '{"score": 0.8500, "count": 50}'
    j2 = '{"score": 0.8520, "count": 50}'
    assert compare_tabular_text(j1, j2, format="json").within_tolerance is True

    # Explicit format rejects invalid text even when byte-identical
    assert compare_tabular_text("not-json", "not-json", format="json").within_tolerance is False
    # Byte-identical NaN/Inf fails closed for JSON and CSV (both explicit and auto)
    assert compare_tabular_text('{"a": NaN}', '{"a": NaN}', format="json").within_tolerance is False
    assert compare_tabular_text('{"a": NaN}', '{"a": NaN}', format="auto").within_tolerance is False
    assert compare_tabular_text("id,score\n1,NaN\n", "id,score\n1,NaN\n", format="csv").within_tolerance is False
    assert compare_tabular_text("id,score\n1,NaN\n", "id,score\n1,NaN\n", format="auto").within_tolerance is False

    # JSON array vs dict wrapper never collides; CSV vs TSV never cross-matches under auto
    assert compare_tabular_text('{"__items__": [1, 2]}', "[1, 2]", format="json").within_tolerance is False
    assert compare_tabular_text("a,b\n1,2\n", "a\tb\n1\t2\n", format="auto").within_tolerance is False

    # Duplicate JSON keys fail closed under both json and auto (even when byte-identical)
    assert compare_tabular_text('{"score": 1.0, "score": 0.5}', '{"score": 999999.0, "score": 0.5}', format="json").within_tolerance is False
    assert compare_tabular_text('{"score": 1.0, "score": 0.5}', '{"score": 1.0, "score": 0.5}', format="auto").within_tolerance is False
    assert compare_tabular_text('{"score": NaN, "score": 0.5}', '{"score": 0.5}', format="auto").within_tolerance is False

    # Oversized >128KB plain text and >4300-digit integer CSV cells do not crash
    big_plain = "a" * 200_000
    assert compare_tabular_text(big_plain, big_plain, format="auto").within_tolerance is True
    assert compare_tabular_text("a," + big_plain + "\n1,2\n", "a," + big_plain + "\n1,2\n", format="csv").within_tolerance is False
    long_id = "9" * 5000
    assert compare_tabular_text(f"id,v\n{long_id},1.0\n", f"id,v\n{long_id},1.001\n", format="csv").within_tolerance is True
    assert compare_tabular_text(f"id,v\n{long_id},1.0\n", f"id,v\n{'8' * 5000},1.0\n", format="csv").within_tolerance is False

    # Trailing blank lines in CSV parse cleanly (and trailing-newline NaN still fails closed)
    assert compare_tabular_text("id,score\n1,0.500\n\n", "id,score\n1,0.501\n\n", format="csv").within_tolerance is True
    assert compare_tabular_text("id,score\n1,NaN\n\n", "id,score\n1,NaN\n\n", format="auto").within_tolerance is False

    # CSV within tolerance vs discrete ID mismatch, int-vs-float drift, duplicate/empty headers
    csv1 = "id,score\n100,0.500\n101,0.750\n"
    csv2 = "id,score\n100,0.501\n101,0.751\n"
    csv3 = "id,score\n100,0.501\n102,0.751\n"
    assert compare_tabular_text(csv1, csv2, format="csv").within_tolerance is True
    assert compare_tabular_text(csv1, csv3, format="csv").within_tolerance is False
    assert compare_tabular_text("id,score\n400,0.5\n", "id,score\n401.0,0.5\n", format="csv", rel_tol=0.01).within_tolerance is False

    # Duplicate headers and empty+numeric headers never drop columns
    assert compare_tabular_text("score,score\n1.0,0.5\n", "score,score\n999999.0,0.5\n", format="csv").within_tolerance is False
    assert compare_tabular_text(",0\n1.0,0.5\n", ",0\n999999.0,0.5\n", format="csv").within_tolerance is False

    # Underscore-separated IDs stay exact strings (not PEP 515 floats); Unicode superscripts do not crash
    assert compare_tabular_text("id,score\n2026_01,0.5\n", "id,score\n2026_02,0.5\n", format="csv").within_tolerance is False
    assert compare_tabular_text("u,v\n²,1.0\n", "u,v\n²,1.001\n", format="csv").within_tolerance is True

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


def test_check_multi_sample_agreement_flags_unstable_non_independent_and_failure_precedence():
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

    # Non-comparable failure ('failed') takes precedence over 'not_judged' regardless of input order
    nc_not_judged = SampleOutcome(sample_index=0, seed=1, verdict="not_judged", node_draws={"load": 1})
    nc_failed = SampleOutcome(sample_index=1, seed=2, verdict="failed", node_draws={"load": 2})
    assert check_multi_sample_agreement([nc_not_judged, nc_failed]).verdict == "failed"
    assert check_multi_sample_agreement([nc_failed, nc_not_judged]).verdict == "failed"


def test_sample_outcome_immutability_and_input_validation():
    sample = SampleOutcome(sample_index=0, seed=1, verdict="better", node_draws={"load": 1})
    with pytest.raises(TypeError):
        sample.node_draws["load"] = True  # type: ignore[index]

    with pytest.raises(ValueError, match="expected SampleOutcome"):
        check_multi_sample_agreement([None])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="expected SampleOutcome"):
        check_multi_sample_agreement([{"seed": 1}])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="seed"):
        SampleOutcome(sample_index=0, seed=True, verdict="better", node_draws={"load": 1})
    with pytest.raises(ValueError, match="node_draws"):
        SampleOutcome(sample_index=0, seed=1, verdict="better", node_draws={"load": True})
    with pytest.raises(ValueError, match="sample_index"):
        SampleOutcome(sample_index=False, seed=1, verdict="better", node_draws={"load": 1})
    with pytest.raises(ValueError, match="min_samples"):
        check_multi_sample_agreement([], min_samples=1)
    assert math.isfinite(DEFAULT_REL_TOL)
