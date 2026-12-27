"""
Backward-compatible facade for the 14-section Academic ML Experiment Record Service.

The modular implementation lives in `app.services.reporting.experiment_record`.
"""

from __future__ import annotations

from app.services.reporting.experiment_record import (
    SECTION_KEYS,
    SECTION_TITLES,
    ExperimentRecordBuilder,
    ExperimentRecordService,
    _compute_cluster_signal_profiles,
)

__all__ = [
    "SECTION_KEYS",
    "SECTION_TITLES",
    "ExperimentRecordBuilder",
    "ExperimentRecordService",
    "_compute_cluster_signal_profiles",
]
