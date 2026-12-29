"""Deterministic output tolerance comparison and multi-sample agreement checks.

Pure Python standard library (zero runtime dependencies). Designed so pipelines
and offline reviewers can deterministically judge:

1. Whether two structured numeric/tabular outputs agree within a declared
   relative/absolute tolerance without treating discrete integers (IDs, counts)
   or booleans as approximate floats.
2. Whether a candidate evaluation outcome holds consistently across multiple
   independent random samples with distinct root seeds and distinct per-node
   effective draw seeds.
"""
from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from blz_evidence.evaluation import ALL_SWAP_VERDICTS, SWAP_PASS_VERDICTS

DEFAULT_REL_TOL = 0.005
DEFAULT_ABS_TOL = 1e-12

COMPARABLE_SWAP_VERDICTS = SWAP_PASS_VERDICTS | frozenset({"worse"})


@dataclass(frozen=True)
class ToleranceComparisonResult:
    """Result of comparing two structured or tabular outputs within tolerance."""

    within_tolerance: bool
    reason: str
    max_rel_diff: float | None = None
    max_diff_key: str | None = None
    checked_keys: int = 0


@dataclass(frozen=True)
class SampleOutcome:
    """One independent sample's seed, per-node effective draws, and verdict."""

    sample_index: int
    seed: int
    verdict: str
    node_draws: Mapping[str, int | None]

    def __post_init__(self) -> None:
        if type(self.sample_index) is not int or self.sample_index < 0:
            raise ValueError(
                f"sample_index must be a non-negative int, got {self.sample_index!r}"
            )
        if type(self.seed) is not int:
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        if not isinstance(self.verdict, str) or self.verdict not in ALL_SWAP_VERDICTS:
            raise ValueError(f"unknown swap verdict {self.verdict!r}")
        if not isinstance(self.node_draws, Mapping):
            raise ValueError("node_draws must be a mapping")
        cleaned: dict[str, int | None] = {}
        for k, v in self.node_draws.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"node_draws key must be a non-empty str, got {k!r}")
            if v is not None and type(v) is not int:
                raise ValueError(
                    f"node_draws[{k!r}] must be an int or None, got {v!r}"
                )
            cleaned[k] = v
        object.__setattr__(self, "node_draws", cleaned)


@dataclass(frozen=True)
class MultiSampleAgreementResult:
    """Combined judgement over multiple independent sample evaluations."""

    agreed: bool
    verdict: str
    reason: str
    sample_count: int
    distinct_seeds: int


def _validate_tolerances(rel_tol: float, abs_tol: float) -> tuple[float, float]:
    if isinstance(rel_tol, bool) or not isinstance(rel_tol, (int, float)):
        raise ValueError(f"rel_tol must be a finite non-negative number, got {rel_tol!r}")
    if isinstance(abs_tol, bool) or not isinstance(abs_tol, (int, float)):
        raise ValueError(f"abs_tol must be a finite non-negative number, got {abs_tol!r}")
    rt, at = float(rel_tol), float(abs_tol)
    if not math.isfinite(rt) or rt < 0:
        raise ValueError(f"rel_tol must be a finite non-negative number, got {rel_tol!r}")
    if not math.isfinite(at) or at < 0:
        raise ValueError(f"abs_tol must be a finite non-negative number, got {abs_tol!r}")
    return rt, at


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, Mapping):
        if not obj:
            return {prefix: {}} if prefix else {}
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(v, key))
        return out
    if isinstance(obj, list):
        if not obj:
            return {prefix: []}
        out = {}
        for idx, item in enumerate(obj):
            out.update(_flatten(item, f"{prefix}[{idx}]"))
        return out
    return {prefix: obj}


def _is_strict_int(v: Any) -> bool:
    return type(v) is int


def _is_real_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float))


def _compare_values(
    left: Any, right: Any, *, rel_tol: float, abs_tol: float
) -> tuple[bool, float | None, str]:
    if isinstance(left, bool) or isinstance(right, bool):
        if isinstance(left, bool) and isinstance(right, bool) and left == right:
            return True, 0.0, ""
        return False, None, f"boolean mismatch ({left!r} vs {right!r})"

    if _is_strict_int(left) and _is_strict_int(right):
        if left == right:
            return True, 0.0, ""
        return False, None, f"integer mismatch ({left} vs {right})"

    if _is_real_number(left) and _is_real_number(right):
        lx, rx = float(left), float(right)
        if not (math.isfinite(lx) and math.isfinite(rx)):
            return False, None, f"non-finite value ({left!r} vs {right!r})"
        diff = abs(lx - rx)
        scale = max(abs(lx), abs(rx))
        if diff <= abs_tol:
            return True, 0.0, ""
        rel = diff / scale if scale > 0 else float("inf")
        if rel <= rel_tol:
            return True, rel, ""
        return False, rel, f"relative difference {rel:.4g} exceeds {rel_tol:.4g}"

    if left == right and type(left) is type(right):
        return True, 0.0, ""
    return False, None, f"value mismatch ({left!r} vs {right!r})"


def compare_numeric_records(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> ToleranceComparisonResult:
    """Compare two structured records deterministically within numeric tolerances.

    Exact equality is required for keys, booleans, discrete integers, strings,
    and nulls. Finite floating-point values agree when their difference is
    within ``max(abs_tol, rel_tol * max(|a|, |b|))``. Non-finite values
    (NaN/Inf), extra/missing keys, or mismatched types fail closed.
    """
    rt, at = _validate_tolerances(rel_tol, abs_tol)
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        raise ValueError("baseline and candidate must both be mappings")

    flat_a = _flatten(baseline)
    flat_b = _flatten(candidate)

    keys_a, keys_b = set(flat_a), set(flat_b)
    if keys_a != keys_b:
        missing = sorted(keys_a - keys_b)
        extra = sorted(keys_b - keys_a)
        parts = []
        if missing:
            parts.append(f"missing keys {missing[:5]}")
        if extra:
            parts.append(f"extra keys {extra[:5]}")
        return ToleranceComparisonResult(
            within_tolerance=False,
            reason="structure differs: " + "; ".join(parts),
            checked_keys=len(keys_a & keys_b),
        )

    worst_rel = 0.0
    worst_key: str | None = None
    for key in sorted(keys_a):
        ok, rel, detail = _compare_values(
            flat_a[key], flat_b[key], rel_tol=rt, abs_tol=at
        )
        if not ok:
            return ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"field {key!r}: {detail}",
                max_rel_diff=rel,
                max_diff_key=key,
                checked_keys=len(keys_a),
            )
        if rel is not None and rel > worst_rel:
            worst_rel = rel
            worst_key = key

    if worst_key is None:
        return ToleranceComparisonResult(
            within_tolerance=True,
            reason="all fields are equal",
            max_rel_diff=0.0,
            max_diff_key=None,
            checked_keys=len(keys_a),
        )
    return ToleranceComparisonResult(
        within_tolerance=True,
        reason=(
            f"all numeric fields agree within {rt:.3%} "
            f"(largest relative difference {worst_rel:.3g} on {worst_key!r})"
        ),
        max_rel_diff=worst_rel,
        max_diff_key=worst_key,
        checked_keys=len(keys_a),
    )


def _parse_cell(cell: str) -> Any:
    stripped = cell.strip()
    if not stripped:
        return ""
    low = stripped.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    # Exact integer (no decimal point or exponent)
    if (stripped.isdigit() or (stripped[0] in "+-" and stripped[1:].isdigit())):
        return int(stripped)
    try:
        return float(stripped)
    except ValueError:
        return stripped


def _parse_delimited(text: str, delimiter: str) -> dict[str, Any] | None:
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if len(rows) < 2 or not rows[0] or len(rows[0]) < 2:
        return None
    header = [h.strip() for h in rows[0]]
    out: dict[str, Any] = {"__header__": header, "__row_count__": len(rows) - 1}
    for r_idx, row in enumerate(rows[1:]):
        if len(row) != len(header):
            return None
        for c_idx, (col, cell) in enumerate(zip(header, row)):
            out[f"row[{r_idx}].{col or c_idx}"] = _parse_cell(cell)
    return out


def _parse_structured_text(text: str, fmt: str) -> dict[str, Any] | None:
    if fmt in ("auto", "json"):
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if isinstance(loaded, Mapping):
            return dict(loaded)
        if isinstance(loaded, list):
            return {"__items__": loaded}
        if fmt == "json":
            return None
    if fmt in ("auto", "csv"):
        parsed = _parse_delimited(text, ",")
        if parsed is not None or fmt == "csv":
            return parsed
    if fmt in ("auto", "tsv"):
        parsed = _parse_delimited(text, "\t")
        if parsed is not None or fmt == "tsv":
            return parsed
    return None


def compare_tabular_text(
    baseline_text: str,
    candidate_text: str,
    *,
    format: str = "auto",
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> ToleranceComparisonResult:
    """Compare two serialized JSON, CSV, or TSV outputs deterministically."""
    rt, at = _validate_tolerances(rel_tol, abs_tol)
    if format not in ("auto", "json", "csv", "tsv"):
        raise ValueError(f"unsupported format {format!r}; expected auto, json, csv, or tsv")
    if not isinstance(baseline_text, str) or not isinstance(candidate_text, str):
        raise ValueError("baseline_text and candidate_text must be strings")
    if baseline_text == candidate_text:
        return ToleranceComparisonResult(
            within_tolerance=True,
            reason="the two outputs are byte-identical",
            max_rel_diff=0.0,
        )
    rec_a = _parse_structured_text(baseline_text, format)
    rec_b = _parse_structured_text(candidate_text, format)
    if rec_a is None or rec_b is None:
        return ToleranceComparisonResult(
            within_tolerance=False,
            reason="outputs differ and could not both be parsed as structured JSON/CSV/TSV",
        )
    return compare_numeric_records(rec_a, rec_b, rel_tol=rt, abs_tol=at)


def check_multi_sample_agreement(
    samples: Sequence[SampleOutcome],
    *,
    min_samples: int = 2,
) -> MultiSampleAgreementResult:
    """Verify verdict stability across independent samples with distinct seeds.

    Requires at least ``min_samples`` (at least 2) completed samples whose root
    seeds are strictly distinct integers and whose per-node effective draw seeds
    cover identical non-empty node sets with strictly distinct integers per node.
    """
    if type(min_samples) is not int or min_samples < 2:
        raise ValueError(f"min_samples must be an int >= 2, got {min_samples!r}")

    items = list(samples)
    count = len(items)
    distinct_seeds = len({s.seed for s in items})

    for s in items:
        if not isinstance(s, SampleOutcome):
            raise ValueError(f"expected SampleOutcome, got {type(s).__name__}")

    # Preserve non-comparable terminal verdicts (such as failed or error)
    non_comparable = [s for s in items if s.verdict not in COMPARABLE_SWAP_VERDICTS]
    if non_comparable:
        first_nc = non_comparable[0]
        return MultiSampleAgreementResult(
            agreed=False,
            verdict=first_nc.verdict,
            reason=f"sample {first_nc.sample_index} ended with non-comparable verdict {first_nc.verdict!r}",
            sample_count=count,
            distinct_seeds=distinct_seeds,
        )

    if count < min_samples:
        return MultiSampleAgreementResult(
            agreed=False,
            verdict="not_judged",
            reason=f"at least {min_samples} completed independent samples are required (got {count})",
            sample_count=count,
            distinct_seeds=distinct_seeds,
        )

    if len({s.sample_index for s in items}) != count:
        return MultiSampleAgreementResult(
            agreed=False,
            verdict="not_judged",
            reason="samples contain duplicate sample_index values",
            sample_count=count,
            distinct_seeds=distinct_seeds,
        )

    if distinct_seeds != count:
        return MultiSampleAgreementResult(
            agreed=False,
            verdict="not_judged",
            reason="samples do not record distinct root seeds",
            sample_count=count,
            distinct_seeds=distinct_seeds,
        )

    key_sets = [set(s.node_draws.keys()) for s in items]
    if not key_sets[0] or any(ks != key_sets[0] for ks in key_sets[1:]):
        return MultiSampleAgreementResult(
            agreed=False,
            verdict="not_judged",
            reason="effective node draws are missing or have mismatched node sets",
            sample_count=count,
            distinct_seeds=distinct_seeds,
        )

    for node_key in sorted(key_sets[0]):
        draws = [s.node_draws[node_key] for s in items]
        if any(d is None for d in draws) or len(set(draws)) != count:
            return MultiSampleAgreementResult(
                agreed=False,
                verdict="not_judged",
                reason=f"effective draws for node {node_key!r} are missing, fixed, or not independent",
                sample_count=count,
                distinct_seeds=distinct_seeds,
            )

    verdicts = [s.verdict for s in items]
    if len(set(verdicts)) != 1:
        seq = " -> ".join(verdicts)
        return MultiSampleAgreementResult(
            agreed=False,
            verdict="unstable",
            reason=f"sample verdict changed across independent draws ({seq})",
            sample_count=count,
            distinct_seeds=distinct_seeds,
        )

    return MultiSampleAgreementResult(
        agreed=True,
        verdict=verdicts[0],
        reason=f"verdict {verdicts[0]!r} confirmed across {count} independent samples",
        sample_count=count,
        distinct_seeds=distinct_seeds,
    )


__all__ = [
    "COMPARABLE_SWAP_VERDICTS",
    "DEFAULT_ABS_TOL",
    "DEFAULT_REL_TOL",
    "MultiSampleAgreementResult",
    "SampleOutcome",
    "ToleranceComparisonResult",
    "check_multi_sample_agreement",
    "compare_numeric_records",
    "compare_tabular_text",
]
