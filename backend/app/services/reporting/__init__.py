"""
Scientific reporting foundation package for SignalML.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.services.reporting.identifiers import (
    REPORT_SCHEMA_VERSION,
    make_artifact_id,
    make_experiment_id,
    make_provenance_report_id,
)

if TYPE_CHECKING:
    from app.services.reporting.artifact_registry import ArtifactRegistryService

__all__ = [
    "REPORT_SCHEMA_VERSION",
    "make_provenance_report_id",
    "make_experiment_id",
    "make_artifact_id",
    "ArtifactRegistryService",
]


def __getattr__(name: str) -> Any:
    if name == "ArtifactRegistryService":
        from app.services.reporting.artifact_registry import ArtifactRegistryService

        return ArtifactRegistryService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
