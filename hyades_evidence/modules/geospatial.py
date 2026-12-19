"""Geospatial expert module registration for Layer 1 types and contracts.

Moves the 8 spatial artifact types, the ``scene-set ~> modality`` coercion,
and the 5 raster contract dimensions (``geo.bands``, ``geo.n_bands``,
``geo.crs``, ``geo.resolution_m``, ``geo.units``) out of core into an explicit
module registration while preserving parity with legacy ``csdp.contract``.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyades_evidence.contract import ContractRegistry
from hyades_evidence.types import ArtifactClass, TypeRegistry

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


__all__ = ["GEOSPATIAL_TYPES", "MODULE_ID", "register_geospatial_module"]
