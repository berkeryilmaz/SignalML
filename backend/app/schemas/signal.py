from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field, field_validator


class SignalWaveformRequest(BaseModel):
    dataset_id: str
    sample_indices: List[int] = Field(default_factory=lambda: [0])
    max_points: int = Field(default=1000)  # Downsample if signal is very long (clamped to 1..50000)
    max_waveforms: int = Field(default=100)  # Clamped to 1..500

    @field_validator("max_points", mode="before")
    @classmethod
    def _clamp_max_points(cls, value: Any) -> int:
        if value is None:
            return 1000
        return max(1, min(int(value), 50000))

    @field_validator("max_waveforms", mode="before")
    @classmethod
    def _clamp_max_waveforms(cls, value: Any) -> int:
        if value is None:
            return 100
        return max(1, min(int(value), 500))


class PipelineStep(BaseModel):
    name: str  # e.g. "to_fixed_length", "normalize_zscore", "peak_asymmetric_window"
    params: Dict[str, Any] = Field(default_factory=dict)


class SignalProcessRequest(BaseModel):
    dataset_id: str
    pipeline: List[PipelineStep]
    save_as_new_dataset: bool = False
    new_dataset_name: Optional[str] = None
    sample_indices: Optional[List[int]] = Field(
        default=None,
        description="0-based sample indices to preview (defaults to [0, 1, 2])",
    )
    sample_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Single 0-based sample index to preview",
    )
    channel_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Channel index for 3D multi-channel datasets",
    )


class SignalExportRequest(BaseModel):
    dataset_id: str
    target_length: Optional[int] = None
    output_format: str = "csv"  # csv, txt, npy, npz
    separate_labels: bool = False
    pipeline: Optional[List[PipelineStep]] = None
    include_id: bool = False
    extra_columns: Optional[List[str]] = None


class SavedPipelineRequest(BaseModel):
    project_id: str
    name: str
    description: str = ""
    steps: List[PipelineStep] = Field(default_factory=list)
    pipeline_id: Optional[str] = None
