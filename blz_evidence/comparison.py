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
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from blz_evidence.evaluation import (
    ALL_SWAP_VERDICTS,
    SWAP_FAIL_VERDICTS,
    SWAP_PASS_VERDICTS,
)

DEFAULT_REL_TOL = 0.005
DEFAULT_ABS_TOL = 1e-12

COMPARABLE_SWAP_VERDICTS = SWAP_PASS_VERDICTS | frozenset({"worse"})

_ASCII_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_ASCII_FLOAT_RE = re.compile(
    r"^[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)$"
)
_NONFINITE_TOKENS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


class _DuplicateJsonKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


class _UnsupportedKeyError(ValueError):
    """Raised when a mapping contains a non-finite or unsupported key type."""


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
        object.__setattr__(self, "node_draws", MappingProxyType(cleaned))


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
    try:
        rt = float(rel_tol)
    except OverflowError as exc:
        raise ValueError(
            f"rel_tol must be a finite non-negative number, got {rel_tol!r}"
        ) from exc
    try:
        at = float(abs_tol)
    except OverflowError as exc:
        raise ValueError(
            f"abs_tol must be a finite non-negative number, got {abs_tol!r}"
        ) from exc
    if not math.isfinite(rt) or rt < 0:
        raise ValueError(f"rel_tol must be a finite non-negative number, got {rel_tol!r}")
    if not math.isfinite(at) or at < 0:
        raise ValueError(f"abs_tol must be a finite non-negative number, got {abs_tol!r}")
    return rt, at


def _format_path(path: tuple[str, ...]) -> str:
    if not path:
        return "<root>"
    out = path[0]
    for seg in path[1:]:
        if seg.startswith("["):
            out += seg
        else:
            out += f".{seg}"
    return out


def _canonical_key(key: Any) -> tuple[Any, ...]:
    """Return a deeply type-tagged canonical key token; fail closed on non-finite/unsafe keys."""
    if key is None:
        return ("None", None)
    if isinstance(key, bool):
        return ("bool", key)
    if isinstance(key, int):
        return ("int", int(key))
    if isinstance(key, float):
        if not math.isfinite(key):
            raise _UnsupportedKeyError(f"non-finite mapping key {key!r}")
        return ("float", key)
    if type(key) is str:
        return ("str", key)
    if type(key) is bytes:
        return ("bytes", key)
    if type(key) is tuple:
        return ("tuple", tuple(_canonical_key(el) for el in key))
    raise _UnsupportedKeyError(f"unsupported mapping key type {type(key).__name__}")


def _key_sort_token(key: Any) -> tuple[str, str]:
    return (type(key).__qualname__, repr(key))


class _ComparisonState:
    __slots__ = ("checked", "worst_rel", "worst_key", "failure")

    def __init__(self) -> None:
        self.checked: int = 0
        self.worst_rel: float = 0.0
        self.worst_key: str | None = None
        self.failure: ToleranceComparisonResult | None = None


def _compare_scalar(
    left: Any, right: Any, *, rel_tol: float, abs_tol: float
) -> tuple[bool, float | None, str]:
    # Booleans are strictly isolated from ints and floats
    if isinstance(left, bool) or isinstance(right, bool):
        if isinstance(left, bool) and isinstance(right, bool) and left == right:
            return True, 0.0, ""
        return False, None, f"boolean mismatch ({left!r} vs {right!r})"

    # Discrete integers (including IntEnum) must match exactly; never coerce int vs float
    if isinstance(left, int) or isinstance(right, int):
        if isinstance(left, int) and isinstance(right, int):
            if left == right:
                return True, 0.0, ""
            return False, None, f"integer mismatch ({left} vs {right})"
        return (
            False,
            None,
            f"type mismatch ({type(left).__name__} {left!r} vs {type(right).__name__} {right!r})",
        )

    # Finite floating-point tolerance check (overflow-safe scaling)
    if isinstance(left, float) or isinstance(right, float):
        if not (isinstance(left, float) and isinstance(right, float)):
            return (
                False,
                None,
                f"type mismatch ({type(left).__name__} {left!r} vs {type(right).__name__} {right!r})",
            )
        if not (math.isfinite(left) and math.isfinite(right)):
            return False, None, f"non-finite value ({left!r} vs {right!r})"
        scale = max(abs(left), abs(right))
        if scale == 0.0:
            return True, 0.0, ""
        diff = abs(left - right)
        if math.isfinite(diff) and diff <= abs_tol:
            return True, 0.0, ""
        rel = abs((left / scale) - (right / scale))
        if rel <= rel_tol:
            return True, rel, ""
        return False, rel, f"relative difference {rel:.4g} exceeds {rel_tol:.4g}"

    # Explicit allowlist of exact scalar types (never invoke open == on arbitrary containers/objects)
    if left is None and right is None:
        return True, 0.0, ""
    if type(left) is str and type(right) is str:
        if left == right:
            return True, 0.0, ""
        return False, None, f"value mismatch ({left!r} vs {right!r})"
    if type(left) is bytes and type(right) is bytes:
        if left == right:
            return True, 0.0, ""
        return False, None, "bytes value mismatch"
    if type(left) in (type(None), str, bytes) and type(right) in (type(None), str, bytes):
        return False, None, f"type mismatch ({type(left).__name__} vs {type(right).__name__})"

    return (
        False,
        None,
        f"unsupported value type ({type(left).__name__} vs {type(right).__name__})",
    )


def _index_mapping(
    mapping: Mapping[Any, Any],
) -> tuple[dict[tuple[Any, ...], tuple[Any, Any]] | None, str]:
    indexed: dict[tuple[Any, ...], tuple[Any, Any]] = {}
    for k, v in mapping.items():
        try:
            ck = _canonical_key(k)
        except _UnsupportedKeyError as exc:
            return None, str(exc)
        if ck in indexed:
            return None, f"ambiguous duplicate canonical mapping key {k!r}"
        indexed[ck] = (k, v)
    return indexed, ""


def _compare_nodes(
    left: Any,
    right: Any,
    path: tuple[str, ...],
    state: _ComparisonState,
    *,
    rel_tol: float,
    abs_tol: float,
) -> None:
    if state.failure is not None:
        return

    # Mapping vs Mapping (deeply typed canonical keys, no flattened path collisions)
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not (isinstance(left, Mapping) and isinstance(right, Mapping)):
            p = _format_path(path)
            state.failure = ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"field {p!r}: structure mismatch ({type(left).__name__} vs {type(right).__name__})",
                max_diff_key=p,
                checked_keys=state.checked,
            )
            return
        map_a, err_a = _index_mapping(left)
        if map_a is None:
            p = _format_path(path)
            state.failure = ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"field {p!r}: {err_a}",
                max_diff_key=p if path else None,
                checked_keys=state.checked,
            )
            return
        map_b, err_b = _index_mapping(right)
        if map_b is None:
            p = _format_path(path)
            state.failure = ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"field {p!r}: {err_b}",
                max_diff_key=p if path else None,
                checked_keys=state.checked,
            )
            return
        keys_a, keys_b = set(map_a), set(map_b)
        if keys_a != keys_b:
            missing = [
                repr(map_a[tk][0])
                for tk in sorted(keys_a - keys_b, key=lambda t: _key_sort_token(map_a[t][0]))
            ]
            extra = [
                repr(map_b[tk][0])
                for tk in sorted(keys_b - keys_a, key=lambda t: _key_sort_token(map_b[t][0]))
            ]
            parts = []
            if missing:
                parts.append(f"missing keys {missing[:5]}")
            if extra:
                parts.append(f"extra keys {extra[:5]}")
            where = f"at {_format_path(path)!r}: " if path else ""
            state.failure = ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"structure differs {where}" + "; ".join(parts),
                max_diff_key=_format_path(path) if path else None,
                checked_keys=state.checked,
            )
            return
        for tk in sorted(keys_a, key=lambda t: _key_sort_token(map_a[t][0])):
            raw_key, val_a = map_a[tk]
            _, val_b = map_b[tk]
            seg = raw_key if type(raw_key) is str else repr(raw_key)
            _compare_nodes(
                val_a, val_b, path + (seg,), state, rel_tol=rel_tol, abs_tol=abs_tol
            )
            if state.failure is not None:
                return
        return

    # list vs list / tuple vs tuple (exact container type + recursive element comparison)
    if type(left) in (list, tuple) or type(right) in (list, tuple):
        if type(left) is not type(right):
            p = _format_path(path)
            state.failure = ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"field {p!r}: sequence type mismatch ({type(left).__name__} vs {type(right).__name__})",
                max_diff_key=p,
                checked_keys=state.checked,
            )
            return
        if len(left) != len(right):
            p = _format_path(path)
            state.failure = ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"field {p!r}: length mismatch ({len(left)} vs {len(right)})",
                max_diff_key=p,
                checked_keys=state.checked,
            )
            return
        for idx, (item_a, item_b) in enumerate(zip(left, right)):
            _compare_nodes(
                item_a,
                item_b,
                path + (f"[{idx}]",),
                state,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            if state.failure is not None:
                return
        return

    # Scalar leaf (allowlisted exact scalars + finite floats; all other containers/objects fail closed)
    state.checked += 1
    ok, rel, detail = _compare_scalar(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
    p = _format_path(path)
    if not ok:
        state.failure = ToleranceComparisonResult(
            within_tolerance=False,
            reason=f"field {p!r}: {detail}",
            max_rel_diff=rel,
            max_diff_key=p,
            checked_keys=state.checked,
        )
        return
    if rel is not None and rel > state.worst_rel:
        state.worst_rel = rel
        state.worst_key = p


def _finalize_comparison(
    state: _ComparisonState, rel_tol: float
) -> ToleranceComparisonResult:
    if state.failure is not None:
        return state.failure
    if state.worst_key is None:
        return ToleranceComparisonResult(
            within_tolerance=True,
            reason="all fields are equal",
            max_rel_diff=0.0,
            max_diff_key=None,
            checked_keys=state.checked,
        )
    return ToleranceComparisonResult(
        within_tolerance=True,
        reason=(
            f"all numeric fields agree within {rel_tol:.3%} "
            f"(largest relative difference {state.worst_rel:.3g} on {state.worst_key!r})"
        ),
        max_rel_diff=state.worst_rel,
        max_diff_key=state.worst_key,
        checked_keys=state.checked,
    )


def compare_numeric_records(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> ToleranceComparisonResult:
    """Compare two structured records deterministically within numeric tolerances.

    Compares structurally without key flattening. Exact equality is required for
    keys (including nested key types), container types (`Mapping`, `list`,
    `tuple`), booleans, discrete integers, strings, bytes, and nulls. Finite
    floating-point values agree when their difference is within
    ``max(abs_tol, rel_tol * max(|a|, |b|))``. Non-finite values (NaN/Inf),
    unsupported containers/types, extra/missing keys, or mismatched types fail
    closed.
    """
    rt, at = _validate_tolerances(rel_tol, abs_tol)
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        raise ValueError("baseline and candidate must both be mappings")
    state = _ComparisonState()
    _compare_nodes(baseline, candidate, (), state, rel_tol=rt, abs_tol=at)
    return _finalize_comparison(state, rt)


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
    if low in _NONFINITE_TOKENS:
        return float(low)
    if "_" in stripped:
        return stripped
    if _ASCII_INT_RE.fullmatch(stripped):
        try:
            return int(stripped)
        except ValueError:
            # Exceeds Python's int_max_str_digits limit; keep exact string representation
            return stripped
    if _ASCII_FLOAT_RE.fullmatch(stripped):
        return float(stripped)
    return stripped


def _parse_delimited(
    text: str, delimiter: str
) -> tuple[list[str], list[list[Any]]] | None:
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error:
        return None
    # Strip trailing blank lines so standard trailing newlines do not break valid CSV/TSV
    while rows and not rows[-1]:
        rows.pop()
    if len(rows) < 2 or not rows[0] or len(rows[0]) < 2:
        return None
    header = [h.strip() for h in rows[0]]
    parsed_rows: list[list[Any]] = []
    for row in rows[1:]:
        if len(row) != len(header):
            return None
        parsed_rows.append([_parse_cell(cell) for cell in row])
    return header, parsed_rows


def _compare_delimited_tables(
    left: tuple[list[str], list[list[Any]]],
    right: tuple[list[str], list[list[Any]]],
    *,
    rel_tol: float,
    abs_tol: float,
) -> ToleranceComparisonResult:
    header_a, rows_a = left
    header_b, rows_b = right
    if header_a != header_b:
        return ToleranceComparisonResult(
            within_tolerance=False,
            reason=f"table headers differ ({header_a!r} vs {header_b!r})",
            max_diff_key="__header__",
        )
    if len(rows_a) != len(rows_b):
        return ToleranceComparisonResult(
            within_tolerance=False,
            reason=f"table row counts differ ({len(rows_a)} vs {len(rows_b)})",
            max_diff_key="__row_count__",
        )
    state = _ComparisonState()
    for r_idx, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        for c_idx, (ca, cb) in enumerate(zip(ra, rb)):
            col_label = (
                f"col[{c_idx}]({header_a[c_idx]})" if header_a[c_idx] else f"col[{c_idx}]"
            )
            _compare_nodes(
                ca,
                cb,
                (f"row[{r_idx}]", col_label),
                state,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            if state.failure is not None:
                return state.failure
    return _finalize_comparison(state, rel_tol)


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateJsonKeyError(f"duplicate JSON object key {k!r}")
        out[k] = v
    return out


def _try_parse_json(text: str) -> tuple[str, Any]:
    """Return ('ok', value), ('duplicate_key', error_str), or ('not_json', None)."""
    try:
        loaded = json.loads(text, object_pairs_hook=_strict_json_object)
    except _DuplicateJsonKeyError as exc:
        return "duplicate_key", str(exc)
    except ValueError:
        return "not_json", None
    if isinstance(loaded, (Mapping, list)):
        return "ok", loaded
    return "not_json", None


def compare_tabular_text(
    baseline_text: str,
    candidate_text: str,
    *,
    format: str = "auto",
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> ToleranceComparisonResult:
    """Compare two serialized JSON, CSV, or TSV outputs deterministically.

    Always parses before judging equality so non-finite numbers (``NaN``/``Inf``),
    duplicate JSON object keys, and malformed payloads under an explicit
    ``format`` fail closed even when both texts are byte-identical. Under
    ``format='auto'``, both inputs must parse under the same structured format
    (never cross-matching CSV with TSV).
    """
    rt, at = _validate_tolerances(rel_tol, abs_tol)
    if format not in ("auto", "json", "csv", "tsv"):
        raise ValueError(
            f"unsupported format {format!r}; expected auto, json, csv, or tsv"
        )
    if not isinstance(baseline_text, str) or not isinstance(candidate_text, str):
        raise ValueError("baseline_text and candidate_text must be strings")

    if format == "json":
        st_a, val_a = _try_parse_json(baseline_text)
        st_b, val_b = _try_parse_json(candidate_text)
        if st_a == "duplicate_key":
            return ToleranceComparisonResult(within_tolerance=False, reason=val_a)
        if st_b == "duplicate_key":
            return ToleranceComparisonResult(within_tolerance=False, reason=val_b)
        if st_a != "ok" or st_b != "ok":
            return ToleranceComparisonResult(
                within_tolerance=False,
                reason="inputs could not both be parsed as structured JSON objects or arrays",
            )
        state = _ComparisonState()
        _compare_nodes(val_a, val_b, (), state, rel_tol=rt, abs_tol=at)
        return _finalize_comparison(state, rt)

    if format in ("csv", "tsv"):
        delim = "," if format == "csv" else "\t"
        tab_a = _parse_delimited(baseline_text, delim)
        tab_b = _parse_delimited(candidate_text, delim)
        if tab_a is None or tab_b is None:
            return ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"inputs could not both be parsed as valid {format.upper()} tables",
            )
        return _compare_delimited_tables(tab_a, tab_b, rel_tol=rt, abs_tol=at)

    # format == "auto": reject duplicate JSON keys immediately and require matching structured format
    st_ja, val_ja = _try_parse_json(baseline_text)
    st_jb, val_jb = _try_parse_json(candidate_text)
    if st_ja == "duplicate_key":
        return ToleranceComparisonResult(within_tolerance=False, reason=val_ja)
    if st_jb == "duplicate_key":
        return ToleranceComparisonResult(within_tolerance=False, reason=val_jb)
    if st_ja == "ok" and st_jb == "ok":
        state = _ComparisonState()
        _compare_nodes(val_ja, val_jb, (), state, rel_tol=rt, abs_tol=at)
        return _finalize_comparison(state, rt)
    if st_ja != st_jb:
        return ToleranceComparisonResult(
            within_tolerance=False,
            reason="format mismatch: only one output parsed as structured JSON",
        )

    for label, delim in (("CSV", ","), ("TSV", "\t")):
        tab_a = _parse_delimited(baseline_text, delim)
        tab_b = _parse_delimited(candidate_text, delim)
        if tab_a is not None and tab_b is not None:
            return _compare_delimited_tables(tab_a, tab_b, rel_tol=rt, abs_tol=at)
        if (tab_a is None) != (tab_b is None):
            return ToleranceComparisonResult(
                within_tolerance=False,
                reason=f"format mismatch: only one output parsed as {label}",
            )

    if baseline_text == candidate_text:
        return ToleranceComparisonResult(
            within_tolerance=True,
            reason="the two outputs are byte-identical",
            max_rel_diff=0.0,
        )
    return ToleranceComparisonResult(
        within_tolerance=False,
        reason="outputs differ and could not both be parsed as structured JSON/CSV/TSV",
    )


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
    for s in items:
        if not isinstance(s, SampleOutcome):
            raise ValueError(f"expected SampleOutcome, got {type(s).__name__}")

    count = len(items)
    distinct_seeds = len({s.seed for s in items})

    # Preserve non-comparable terminal verdicts with deterministic precedence
    # (hard failures such as 'failed' take precedence over inconclusive verdicts like 'not_judged').
    non_comparable = [s for s in items if s.verdict not in COMPARABLE_SWAP_VERDICTS]
    if non_comparable:
        chosen = min(
            non_comparable,
            key=lambda s: (
                0 if s.verdict in SWAP_FAIL_VERDICTS else 1,
                s.sample_index,
                s.verdict,
            ),
        )
        return MultiSampleAgreementResult(
            agreed=False,
            verdict=chosen.verdict,
            reason=f"sample {chosen.sample_index} ended with non-comparable verdict {chosen.verdict!r}",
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
        ordered = [s.verdict for s in sorted(items, key=lambda x: x.sample_index)]
        seq = " -> ".join(ordered)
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
