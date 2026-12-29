"""Layer 1 — Module-extensible fine edge contracts.

The relation is monotone and lenient: a registered dimension comparator runs
only when BOTH producer and consumer declare that dimension. Undeclared
dimensions never false-fire, and adding a declaration only ever tightens edges
where both sides declare it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

DimensionComparator = Callable[[Any, Any], list[str]]
GroupRule = Callable[[Mapping[str, Any], Mapping[str, Any]], list[str]]

_LEGACY_GEO_KEYS: dict[str, str] = {
    "bands": "geo.bands",
    "n_bands": "geo.n_bands",
    "crs": "geo.crs",
    "resolution": "geo.resolution_m",
    "units": "geo.units",
}


class Contract:
    """Immutable namespaced structural contract of an artifact at an edge.

    Accepts ``dimensions={"tabular.columns": ...}`` and/or legacy flat raster
    keyword arguments (``bands``, ``n_bands``, ``crs``, ``resolution``,
    ``units``) normalized into ``geo.*`` keys for backward compatibility.
    """

    __slots__ = ("_dimensions",)

    def __init__(
        self,
        dimensions: Mapping[str, Any] | None = None,
        *,
        bands: tuple[str, ...] | list[str] | None = None,
        n_bands: int | None = None,
        crs: str | None = None,
        resolution: float | None = None,
        units: str | None = None,
    ) -> None:
        merged: dict[str, Any] = {}
        if dimensions is not None:
            for k, v in dimensions.items():
                if v is not None:
                    merged[_LEGACY_GEO_KEYS.get(k, k)] = _freeze_value(v)
        legacy = {
            "geo.bands": tuple(bands) if bands is not None else None,
            "geo.n_bands": n_bands,
            "geo.crs": crs,
            "geo.resolution_m": resolution,
            "geo.units": units,
        }
        for k, v in legacy.items():
            if v is not None:
                merged[k] = _freeze_value(v)
        self._dimensions = MappingProxyType(merged)

    @property
    def dimensions(self) -> Mapping[str, Any]:
        return self._dimensions

    def get(self, key: str, default: Any = None) -> Any:
        return self._dimensions.get(key, default)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Contract):
            return NotImplemented
        return dict(self._dimensions) == dict(other._dimensions)

    def __repr__(self) -> str:
        return f"Contract({dict(self._dimensions)!r})"


def _freeze_value(v: Any) -> Any:
    if isinstance(v, list):
        return tuple(_freeze_value(x) for x in v)
    if isinstance(v, dict):
        return MappingProxyType({k: _freeze_value(val) for k, val in v.items()})
    return v


@dataclass(frozen=True)
class _DimensionEntry:
    name: str
    module: str
    comparator: DimensionComparator


@dataclass(frozen=True)
class _GroupEntry:
    name: str
    module: str
    rule: GroupRule


class ContractRegistry:
    """Registry of namespaced dimension comparators and coupled group rules."""

    def __init__(self) -> None:
        self._dimensions: dict[str, _DimensionEntry] = {}
        self._groups: dict[str, _GroupEntry] = {}

    def register_dimension(
        self,
        name: str,
        comparator: DimensionComparator,
        *,
        module: str,
    ) -> None:
        """Register a single-dimension comparator under a namespaced key."""
        if "." not in name or not module:
            raise ValueError(
                f"dimension {name!r} must be namespaced (e.g. 'tabular.columns') with non-empty module"
            )
        existing = self._dimensions.get(name)
        entry = _DimensionEntry(name=name, module=module, comparator=comparator)
        if existing is not None:
            if existing == entry:
                return
            raise ValueError(
                f"dimension {name!r} already registered by module {existing.module!r}"
            )
        self._dimensions[name] = entry

    def register_group_rule(
        self,
        name: str,
        rule: GroupRule,
        *,
        module: str,
    ) -> None:
        """Register a coupled multi-dimension rule (e.g. ``geo.bands`` + ``geo.n_bands``)."""
        if "." not in name or not module:
            raise ValueError(
                f"group rule {name!r} must be namespaced with non-empty module"
            )
        existing = self._groups.get(name)
        entry = _GroupEntry(name=name, module=module, rule=rule)
        if existing is not None:
            if existing == entry:
                return
            raise ValueError(
                f"group rule {name!r} already registered by module {existing.module!r}"
            )
        self._groups[name] = entry

    @property
    def registered_dimensions(self) -> frozenset[str]:
        return frozenset(self._dimensions.keys())

    @property
    def registered_groups(self) -> frozenset[str]:
        return frozenset(self._groups.keys())

    def conflicts(self, producer: Contract, consumer: Contract) -> list[str]:
        """Return single-dimension conflict descriptions where producer fails consumer."""
        p_dims = producer.dimensions
        c_dims = consumer.dimensions
        out: list[str] = []
        for entry in self._groups.values():
            out.extend(entry.rule(p_dims, c_dims))
        for name, entry in self._dimensions.items():
            if name in p_dims and name in c_dims:
                out.extend(entry.comparator(p_dims[name], c_dims[name]))
        return out


def core_contract_registry() -> ContractRegistry:
    """Return a fresh empty core contract registry (domain modules fill dimensions)."""
    return ContractRegistry()


__all__ = [
    "Contract",
    "ContractRegistry",
    "DimensionComparator",
    "GroupRule",
    "core_contract_registry",
]
