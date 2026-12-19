"""Layer 1 — Module-extensible artifact type vocabulary and assignability relation.

Core owns only domain-neutral types and the assignability/coercion rules.
Domain expert modules (geospatial, tabular/insurance, video, ...) register
their own types, monotone subtypes (``A <: B``), and advisory coercions
(``A ~> B via op``).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

UNSPECIFIED = "unspecified"


class ArtifactClass(str, Enum):
    """Four storage/authority artifact classes shared across all domains."""

    DATA = "data"
    CODE = "code"
    WEIGHTS = "weights"
    ANALYTIC = "analytic"

    def __str__(self) -> str:
        return self.value


#: Domain-neutral base artifact types owned by core.
CORE_ARTIFACT_TYPES: dict[str, ArtifactClass] = {
    "table": ArtifactClass.DATA,
    "dataset": ArtifactClass.DATA,
    "document": ArtifactClass.DATA,
    "media": ArtifactClass.DATA,
    "data_description": ArtifactClass.ANALYTIC,
    "code": ArtifactClass.CODE,
    "model": ArtifactClass.WEIGHTS,
    "weights": ArtifactClass.WEIGHTS,
    "metric": ArtifactClass.ANALYTIC,
    "analytic": ArtifactClass.ANALYTIC,
    "result": ArtifactClass.ANALYTIC,
    "deliverable": ArtifactClass.ANALYTIC,
}


@dataclass(frozen=True)
class TypeRegistration:
    """One registered artifact type and its owning module."""

    name: str
    module: str
    artifact_class: ArtifactClass | None = None


@dataclass(frozen=True)
class Coercion:
    """Advisory conversion ``source ~> target via op``. Never makes an edge valid."""

    source: str
    target: str
    op: str
    module: str = "core"


class TypeRegistry:
    """Registry of artifact types, monotone subtypes, and advisory coercions."""

    def __init__(self) -> None:
        self._types: dict[str, TypeRegistration] = {}
        self._subtypes: dict[tuple[str, str], str] = {}
        self._coercions: dict[tuple[str, str], Coercion] = {}

    def register_type(
        self,
        name: str,
        *,
        module: str,
        artifact_class: ArtifactClass | None = None,
    ) -> None:
        """Register an artifact type. Idempotent on identical re-registration."""
        if not name or not module:
            raise ValueError("type name and module must be non-empty")
        existing = self._types.get(name)
        reg = TypeRegistration(name=name, module=module, artifact_class=artifact_class)
        if existing is not None:
            if existing == reg:
                return
            raise ValueError(
                f"artifact type {name!r} already registered by module {existing.module!r} "
                f"(class={existing.artifact_class}); conflicting registration from {module!r}"
            )
        self._types[name] = reg

    def register_subtype(self, source: str, target: str, *, module: str) -> None:
        """Declare ``source <: target`` (monotone: only accepts more edges)."""
        if source not in self._types:
            raise ValueError(f"unknown source type {source!r}")
        if target not in self._types:
            raise ValueError(f"unknown target type {target!r}")
        if source == target:
            return
        pair = (source, target)
        existing = self._subtypes.get(pair)
        if existing is not None:
            if existing == module:
                return
            raise ValueError(
                f"subtype {source!r} <: {target!r} already registered by {existing!r}"
            )
        self._subtypes[pair] = module

    def register_coercion(
        self, source: str, target: str, op: str, *, module: str
    ) -> None:
        """Register advisory coercion ``source ~> target via op``."""
        if source not in self._types:
            raise ValueError(f"unknown source type {source!r}")
        if target not in self._types:
            raise ValueError(f"unknown target type {target!r}")
        if not op:
            raise ValueError("coercion op must be non-empty")
        coercion = Coercion(source=source, target=target, op=op, module=module)
        existing = self._coercions.get((source, target))
        if existing is not None:
            if existing == coercion:
                return
            raise ValueError(
                f"coercion {source!r} ~> {target!r} already registered as {existing.op!r} "
                f"by {existing.module!r}"
            )
        self._coercions[(source, target)] = coercion

    @property
    def artifact_types(self) -> frozenset[str]:
        return frozenset(self._types.keys())

    @property
    def subtypes(self) -> frozenset[tuple[str, str]]:
        return frozenset(self._subtypes.keys())

    @property
    def coercions(self) -> tuple[Coercion, ...]:
        return tuple(self._coercions.values())

    def types_for_module(self, module: str) -> frozenset[str]:
        return frozenset(r.name for r in self._types.values() if r.module == module)

    def artifact_class_for(self, kind: str) -> ArtifactClass | None:
        reg = self._types.get(kind)
        return reg.artifact_class if reg is not None else None

    def assignable(self, source: str, target: str) -> bool:
        """True iff ``source == target`` or ``source <: target`` (transitively).

        Coercions never make an edge assignable.
        """
        if source == target:
            return True
        if source not in self._types or target not in self._types:
            return False
        seen: set[str] = {source}
        frontier = [source]
        while frontier:
            cur = frontier.pop()
            for s, t in self._subtypes:
                if s != cur or t in seen:
                    continue
                if t == target:
                    return True
                seen.add(t)
                frontier.append(t)
        return False

    def assignable_to_any(self, source: str, accepts: Iterable[str]) -> bool:
        """True iff ``source`` is assignable to any type in ``accepts``."""
        return any(self.assignable(source, target) for target in accepts)

    def coercion_for(self, source: str, target: str) -> Coercion | None:
        """Return registered advisory coercion for ``source ~> target``, else None."""
        return self._coercions.get((source, target))


def core_type_registry() -> TypeRegistry:
    """Return a fresh registry seeded with domain-neutral core types only."""
    registry = TypeRegistry()
    for kind, klass in CORE_ARTIFACT_TYPES.items():
        registry.register_type(kind, module="core", artifact_class=klass)
    return registry


__all__ = [
    "CORE_ARTIFACT_TYPES",
    "UNSPECIFIED",
    "ArtifactClass",
    "Coercion",
    "TypeRegistration",
    "TypeRegistry",
    "core_type_registry",
]
