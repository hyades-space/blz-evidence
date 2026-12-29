"""Geospatial expert module registration for Layer 1 types and contracts.

Moves the 8 spatial artifact types, the ``scene-set ~> modality`` coercion,
and the 5 raster contract dimensions (``geo.bands``, ``geo.n_bands``,
``geo.crs``, ``geo.resolution_m``, ``geo.units``) out of core into an explicit
module registration while preserving parity with legacy ``csdp.contract``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
import math
from typing import Any

from blazerops_evidence.contract import ContractRegistry
from blazerops_evidence.evaluation import RuleCheckOutcome
from blazerops_evidence.types import ArtifactClass, TypeRegistry

MODULE_ID = "hyades.geospatial"

GEOSPATIAL_TYPES: dict[str, ArtifactClass] = {
    "roi": ArtifactClass.DATA,
    "scene-set": ArtifactClass.DATA,
    "modality": ArtifactClass.DATA,
    "vector": ArtifactClass.DATA,
    "cube": ArtifactClass.DATA,
    "chips": ArtifactClass.DATA,
    "embedding-field": ArtifactClass.DATA,
    "index": ArtifactClass.ANALYTIC,
}


def _band_count(dims: Mapping[str, Any]) -> int | None:
    bands = dims.get("geo.bands")
    if bands is not None:
        return len(bands)
    n_bands = dims.get("geo.n_bands")
    return int(n_bands) if n_bands is not None else None


def _check_geo_bands(
    producer: Mapping[str, Any], consumer: Mapping[str, Any]
) -> list[str]:
    p_n, c_n = _band_count(producer), _band_count(consumer)
    if p_n is not None and c_n is not None and p_n != c_n:
        return [f"band count: producer emits {p_n}, consumer expects {c_n}"]
    p_bands, c_bands = producer.get("geo.bands"), consumer.get("geo.bands")
    if p_bands is not None and c_bands is not None and tuple(p_bands) != tuple(c_bands):
        return [f"band order/names: {list(p_bands)} != {list(c_bands)}"]
    return []


def _check_crs(producer: Any, consumer: Any) -> list[str]:
    if producer and consumer and producer != consumer:
        return [f"CRS: producer {producer} != consumer {consumer}"]
    return []


def _check_resolution(producer: Any, consumer: Any) -> list[str]:
    if producer != consumer:
        return [f"resolution: producer {producer}m != consumer {consumer}m"]
    return []


def _check_units(producer: Any, consumer: Any) -> list[str]:
    if producer and consumer and producer != consumer:
        return [f"units: producer {producer!r} != consumer {consumer!r}"]
    return []


def register_geospatial_module(
    types: TypeRegistry, contracts: ContractRegistry
) -> None:
    """Register geospatial types, coercions, and raster contract comparators."""
    for kind, klass in GEOSPATIAL_TYPES.items():
        types.register_type(kind, module=MODULE_ID, artifact_class=klass)
    types.register_coercion("scene-set", "modality", "reproject", module=MODULE_ID)
    contracts.register_group_rule("geo.bands", _check_geo_bands, module=MODULE_ID)
    contracts.register_dimension("geo.crs", _check_crs, module=MODULE_ID)
    contracts.register_dimension(
        "geo.resolution_m", _check_resolution, module=MODULE_ID
    )
    contracts.register_dimension("geo.units", _check_units, module=MODULE_ID)


def check_spatial_disjointness(
    train_cells: Iterable[str],
    test_cells: Iterable[str],
    *,
    check_id: str = "geo.spatial_disjointness",
    buffer_neighbors: Mapping[str, Iterable[str]] | None = None,
) -> RuleCheckOutcome:
    """Verify zero spatial-cell overlap (and optional buffer-ring separation)
    between training and test partitions for Layer 3 ``rule_and_invariant``."""
    train_set = {str(c) for c in train_cells}
    test_set = {str(c) for c in test_cells}
    if not train_set or not test_set:
        return RuleCheckOutcome(
            check_id=check_id,
            passed=False,
            support_n=len(test_set),
            observed={"direct_overlap": 0, "buffer_overlap": 0},
            expected={"direct_overlap": 0, "buffer_overlap": 0},
            detail="empty train or test cells",
        )
    direct_overlap = sorted(train_set & test_set)
    buffer_overlap: list[str] = []
    if buffer_neighbors is not None:
        buffered_train: set[str] = set()
        for cell in train_set:
            buffered_train.update(str(n) for n in buffer_neighbors.get(cell, ()))
        buffer_overlap = sorted((buffered_train & test_set) - set(direct_overlap))
    leaked = len(direct_overlap) + len(buffer_overlap)
    detail = ""
    if leaked:
        parts = []
        if direct_overlap:
            parts.append(f"{len(direct_overlap)} direct overlap cell(s), e.g. {direct_overlap[:3]}")
        if buffer_overlap:
            parts.append(f"{len(buffer_overlap)} buffer-adjacent cell(s), e.g. {buffer_overlap[:3]}")
        detail = "; ".join(parts)
    return RuleCheckOutcome(
        check_id=check_id,
        passed=(leaked == 0 and len(train_set) > 0 and len(test_set) > 0),
        support_n=len(test_set),
        observed={"direct_overlap": len(direct_overlap), "buffer_overlap": len(buffer_overlap)},
        expected={"direct_overlap": 0, "buffer_overlap": 0},
        detail=detail,
    )


def _to_epoch_seconds(value: float | int | str | datetime) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"non-finite timestamp {value!r}")
        return f
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"timezone-naive datetime is not allowed: {value!r}")
        return value.timestamp()
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(f"timezone-naive ISO-8601 timestamp is not allowed: {value!r}")
        return dt.timestamp()
    raise ValueError(f"unsupported timestamp value {value!r}")


def check_temporal_disjointness(
    train_timestamps: Iterable[float | int | str | datetime],
    test_timestamps: Iterable[float | int | str | datetime],
    *,
    check_id: str = "geo.temporal_disjointness",
    min_gap_seconds: float = 0.0,
) -> RuleCheckOutcome:
    """Verify every test observation occurs strictly after the latest training
    observation by at least ``min_gap_seconds`` (prevents same-pass / future leakage)."""
    if not math.isfinite(min_gap_seconds) or min_gap_seconds < 0.0:
        raise ValueError(f"min_gap_seconds must be finite and non-negative, got {min_gap_seconds!r}")
    train_s = [_to_epoch_seconds(t) for t in train_timestamps]
    test_s = [_to_epoch_seconds(t) for t in test_timestamps]
    if not train_s or not test_s:
        return RuleCheckOutcome(
            check_id=check_id,
            passed=False,
            support_n=len(test_s),
            detail="empty train or test timestamps",
        )
    max_train = max(train_s)
    min_test = min(test_s)
    gap = min_test - max_train
    passed = gap > min_gap_seconds if min_gap_seconds == 0.0 else gap >= min_gap_seconds
    return RuleCheckOutcome(
        check_id=check_id,
        passed=passed,
        support_n=len(test_s),
        observed={"gap_seconds": round(gap, 6)},
        expected={"min_gap_seconds": min_gap_seconds},
        detail="" if passed else f"temporal gap {gap:.3f}s violates required gap {min_gap_seconds:.3f}s",
    )


__all__ = [
    "GEOSPATIAL_TYPES",
    "MODULE_ID",
    "check_spatial_disjointness",
    "check_temporal_disjointness",
    "register_geospatial_module",
]
