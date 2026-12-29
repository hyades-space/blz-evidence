"""Domain expert module registrars for ``blz-evidence`` Layer 1."""
from __future__ import annotations

from blz_evidence.modules.geospatial import MODULE_ID as GEOSPATIAL_MODULE
from blz_evidence.modules.geospatial import register_geospatial_module
from blz_evidence.modules.tabular import MODULE_ID as TABULAR_MODULE
from blz_evidence.modules.tabular import register_tabular_module
from blz_evidence.modules.video import MODULE_ID as VIDEO_MODULE
from blz_evidence.modules.video import register_video_module

__all__ = [
    "GEOSPATIAL_MODULE",
    "TABULAR_MODULE",
    "VIDEO_MODULE",
    "register_geospatial_module",
    "register_tabular_module",
    "register_video_module",
]
