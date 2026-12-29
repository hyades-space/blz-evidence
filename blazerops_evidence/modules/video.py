"""Video expert module registration for Layer 1 types and contracts.

Demonstrates a second non-spatial domain module plugging cleanly into the same
registry interface without touching core.
"""
from __future__ import annotations

from typing import Any

from blazerops_evidence.contract import ContractRegistry
from blazerops_evidence.types import ArtifactClass, TypeRegistry

MODULE_ID = "hyades.video"

VIDEO_TYPES: dict[str, ArtifactClass] = {
    "video-stream": ArtifactClass.DATA,
    "frame-set": ArtifactClass.DATA,
}


def _check_codec(producer: Any, consumer: Any) -> list[str]:
    if producer and consumer and producer != consumer:
        return [f"video.codec: producer {producer!r} != consumer {consumer!r}"]
    return []


def _check_fps(producer: Any, consumer: Any) -> list[str]:
    if float(producer) != float(consumer):
        return [f"video.fps: producer {producer} != consumer {consumer}"]
    return []


def register_video_module(
    types: TypeRegistry, contracts: ContractRegistry
) -> None:
    """Register video types, coercion, and stream contract comparators."""
    for kind, klass in VIDEO_TYPES.items():
        types.register_type(kind, module=MODULE_ID, artifact_class=klass)
    types.register_subtype("video-stream", "media", module=MODULE_ID)
    types.register_coercion("video-stream", "frame-set", "frame_sample", module=MODULE_ID)
    contracts.register_dimension("video.codec", _check_codec, module=MODULE_ID)
    contracts.register_dimension("video.fps", _check_fps, module=MODULE_ID)


__all__ = ["MODULE_ID", "VIDEO_TYPES", "register_video_module"]
