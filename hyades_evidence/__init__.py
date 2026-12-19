"""The BlazerOps evidence protocol (``hyades-evidence``).

Pure Python with zero runtime dependencies (optional ``[bootstrap]`` extra for
vectorised ``paired_bootstrap``). Three composable layers:

- Layer 1 (``types``, ``contract``, ``modules``): domain-neutral vocabulary and
  module-extensible edge contract registries.
- Layer 2 (``proof``, ``bom``): execution and custody bill of materials.
- Layer 3 (``acceptance``, ``evaluation``): generalized evaluation and
  acceptance records.
"""
from __future__ import annotations

from hyades_evidence.contract import Contract, ContractRegistry, core_contract_registry
from hyades_evidence.types import (
    CORE_ARTIFACT_TYPES,
    UNSPECIFIED,
    ArtifactClass,
    Coercion,
    TypeRegistry,
    core_type_registry,
)

__version__ = "0.1.0"
SCHEMA_VERSION = "1.0"

__all__ = [
    "CORE_ARTIFACT_TYPES",
    "SCHEMA_VERSION",
    "UNSPECIFIED",
    "ArtifactClass",
    "Coercion",
    "Contract",
    "ContractRegistry",
    "TypeRegistry",
    "__version__",
    "core_contract_registry",
    "core_type_registry",
]
