"""Unit tests for Layer 1 ContractRegistry across geospatial, tabular, and video."""
from __future__ import annotations

import pytest

from blazerops_evidence import Contract, core_contract_registry, core_type_registry
from blazerops_evidence.modules import (
    register_geospatial_module,
    register_tabular_module,
    register_video_module,
)


def test_core_contract_registry_has_no_domain_dimensions():
    cr = core_contract_registry()
    assert cr.registered_dimensions == frozenset()
    assert cr.registered_groups == frozenset()
    assert cr.conflicts(Contract(crs="EPSG:4326"), Contract(crs="EPSG:32632")) == []


def test_geospatial_raster_contract_parity_with_legacy_csdp():
    tr = core_type_registry()
    cr = core_contract_registry()
    register_geospatial_module(tr, cr)

    # Identical / partial contracts pass (lenient)
    assert cr.conflicts(Contract(crs="EPSG:32632"), Contract()) == []
    assert cr.conflicts(Contract(bands=("B2", "B3", "B4")), Contract(n_bands=3)) == []

    # Band count mismatch
    conflicts = cr.conflicts(Contract(bands=("B2", "B3", "B4")), Contract(n_bands=4))
    assert conflicts == ["band count: producer emits 3, consumer expects 4"]

    # Band order mismatch
    conflicts = cr.conflicts(Contract(bands=("B4", "B3", "B2")), Contract(bands=("B2", "B3", "B4")))
    assert conflicts == ["band order/names: ['B4', 'B3', 'B2'] != ['B2', 'B3', 'B4']"]

    # CRS, resolution, units mismatches
    conflicts = cr.conflicts(
        Contract(crs="EPSG:4326", resolution=10.0, units="reflectance"),
        Contract(crs="EPSG:32632", resolution=20.0, units="radiance"),
    )
    assert len(conflicts) == 3
    assert any("CRS" in c for c in conflicts)
    assert any("resolution" in c for c in conflicts)
    assert any("units" in c for c in conflicts)


def test_tabular_insurance_contract_checks():
    tr = core_type_registry()
    cr = core_contract_registry()
    register_tabular_module(tr, cr)
    # Idempotent re-registration must succeed
    register_tabular_module(tr, cr)

    producer = Contract({
        "tabular.columns": {"policy_id": "string", "amount": "decimal", "extra": "int64"},
        "tabular.primary_key": ["policy_id"],
        "tabular.grain": "policy_term",
        "tabular.currency": "NZD",
    })
    consumer_ok = Contract({
        "tabular.columns": {"policy_id": "string", "amount": "decimal"},
        "tabular.grain": "policy_term",
        "tabular.currency": "NZD",
    })
    assert cr.conflicts(producer, consumer_ok) == []

    consumer_bad = Contract({
        "tabular.columns": {"policy_id": "string", "amount": "float64", "claim_date": "date"},
        "tabular.currency": "AUD",
    })
    conflicts = cr.conflicts(producer, consumer_bad)
    assert len(conflicts) == 3
    assert any("claim_date" in c for c in conflicts)
    assert any("amount" in c and "decimal" in c for c in conflicts)
    assert any("tabular.currency" in c for c in conflicts)


def test_video_contract_checks_and_conflict_refusal():
    tr = core_type_registry()
    cr = core_contract_registry()
    register_video_module(tr, cr)
    # Idempotent re-register
    register_video_module(tr, cr)

    assert cr.conflicts(Contract({"video.codec": "h264", "video.fps": 30}), Contract({"video.codec": "h264", "video.fps": 30.0})) == []
    conflicts = cr.conflicts(Contract({"video.codec": "h264", "video.fps": 30}), Contract({"video.codec": "vp9", "video.fps": 24}))
    assert len(conflicts) == 2

    with pytest.raises(ValueError, match="must be namespaced"):
        cr.register_dimension("fps", lambda a, b: [], module="other")

    with pytest.raises(ValueError, match="already registered"):
        cr.register_dimension("video.fps", lambda a, b: [], module="other")
