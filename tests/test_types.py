"""Unit tests for Layer 1 TypeRegistry and domain module isolation."""
from __future__ import annotations

import pytest

from blazerops_evidence import ArtifactClass, core_contract_registry, core_type_registry
from blazerops_evidence.modules import (
    GEOSPATIAL_MODULE,
    VIDEO_MODULE,
    register_geospatial_module,
    register_tabular_module,
    register_video_module,
)


def test_core_type_registry_is_domain_neutral():
    tr = core_type_registry()
    for neutral in ("table", "dataset", "document", "media", "code", "model", "weights", "metric", "analytic", "result", "deliverable", "data_description"):
        assert neutral in tr.artifact_types
    for spatial in ("roi", "scene-set", "modality", "vector", "cube", "chips", "embedding-field", "index"):
        assert spatial not in tr.artifact_types
    assert tr.artifact_class_for("table") is ArtifactClass.DATA
    assert tr.artifact_class_for("weights") is ArtifactClass.WEIGHTS
    assert tr.artifact_class_for("unknown") is None


def test_geospatial_module_registers_spatial_types_and_coercion():
    tr = core_type_registry()
    cr = core_contract_registry()
    register_geospatial_module(tr, cr)
    # Idempotent re-registration succeeds
    register_geospatial_module(tr, cr)

    assert "cube" in tr.types_for_module(GEOSPATIAL_MODULE)
    assert tr.assignable("cube", "cube")
    assert not tr.assignable("scene-set", "modality")
    coercion = tr.coercion_for("scene-set", "modality")
    assert coercion is not None
    assert coercion.op == "reproject"
    assert coercion.module == GEOSPATIAL_MODULE


def test_video_module_subtype_and_coercion():
    tr = core_type_registry()
    cr = core_contract_registry()
    register_video_module(tr, cr)

    assert "video-stream" in tr.types_for_module(VIDEO_MODULE)
    assert tr.assignable("video-stream", "media")
    assert tr.assignable_to_any("video-stream", ["table", "media"])
    assert not tr.assignable("media", "video-stream")
    assert not tr.assignable("video-stream", "frame-set")
    coercion = tr.coercion_for("video-stream", "frame-set")
    assert coercion is not None and coercion.op == "frame_sample"


def test_transitive_subtype_assignability():
    tr = core_type_registry()
    tr.register_type("ledger", module="insurance", artifact_class=ArtifactClass.DATA)
    tr.register_type("claims-ledger", module="insurance", artifact_class=ArtifactClass.DATA)
    tr.register_subtype("ledger", "table", module="insurance")
    tr.register_subtype("claims-ledger", "ledger", module="insurance")

    assert tr.assignable("claims-ledger", "table")
    assert not tr.assignable("table", "claims-ledger")


def test_conflicting_registrations_refused():
    tr = core_type_registry()
    cr = core_contract_registry()
    register_geospatial_module(tr, cr)
    register_tabular_module(tr, cr)

    with pytest.raises(ValueError, match="already registered"):
        tr.register_type("cube", module="other.module", artifact_class=ArtifactClass.DATA)

    with pytest.raises(ValueError, match="unknown source type"):
        tr.register_subtype("nonexistent", "table", module="other")

    with pytest.raises(ValueError, match="already registered"):
        tr.register_coercion("scene-set", "modality", "other_op", module="other")
