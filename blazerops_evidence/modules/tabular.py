"""Tabular / enterprise data analysis module registration for Layer 1 contracts.

Provides fine edge contract comparators for non-spatial tabular workloads
(e.g. insurance remediation, financial reconciliation, transactional tables):
required columns and dtypes, primary keys, grain, and currency.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from blazerops_evidence.contract import ContractRegistry
from blazerops_evidence.types import TypeRegistry

MODULE_ID = "hyades.tabular"


def _check_columns(producer: Any, consumer: Any) -> list[str]:
    """Producer columns must supply every column (and compatible dtype) consumer requires."""
    if isinstance(producer, Mapping) and isinstance(consumer, Mapping):
        issues: list[str] = []
        for col, expected_dtype in consumer.items():
            if col not in producer:
                issues.append(f"tabular.columns: missing required column {col!r}")
            elif expected_dtype and producer[col] and producer[col] != expected_dtype:
                issues.append(
                    f"tabular.columns: column {col!r} dtype producer {producer[col]!r} "
                    f"!= consumer {expected_dtype!r}"
                )
        return issues
    p_cols = set(producer)
    c_cols = list(consumer)
    missing = [col for col in c_cols if col not in p_cols]
    if missing:
        return [f"tabular.columns: missing required columns {missing}"]
    return []


def _check_exact(label: str):
    def _cmp(producer: Any, consumer: Any) -> list[str]:
        if producer != consumer:
            return [f"{label}: producer {producer!r} != consumer {consumer!r}"]
        return []

    return _cmp


_CHECK_PRIMARY_KEY = _check_exact("tabular.primary_key")
_CHECK_GRAIN = _check_exact("tabular.grain")
_CHECK_CURRENCY = _check_exact("tabular.currency")


def register_tabular_module(
    types: TypeRegistry, contracts: ContractRegistry
) -> None:
    """Register tabular fine edge contract comparators (uses core ``table`` type)."""
    _ = types  # core already owns `table` and `dataset`
    contracts.register_dimension("tabular.columns", _check_columns, module=MODULE_ID)
    contracts.register_dimension("tabular.primary_key", _CHECK_PRIMARY_KEY, module=MODULE_ID)
    contracts.register_dimension("tabular.grain", _CHECK_GRAIN, module=MODULE_ID)
    contracts.register_dimension("tabular.currency", _CHECK_CURRENCY, module=MODULE_ID)


__all__ = ["MODULE_ID", "register_tabular_module"]
