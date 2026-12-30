from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, model_validator


class TrainingConfig(BaseModel):
    model_id: str
    dataset_id: str
    val_dataset_id: Optional[str] = None
    test_dataset_id: Optional[str] = None
    epochs: int = Field(default=20, ge=1, le=1000)
    batch_size: int = Field(default=32, ge=1, le=2048)
    learning_rate: float = Field(default=0.001, gt=0.0)
    optimizer: str = Field(default="adam")  # adam, sgd, rmsprop, adamw
    loss: Optional[str] = None  # auto-detected if None
    metrics: Optional[List[str]] = Field(default=None)
    val_split: float = Field(default=0.2, ge=0.0, le=0.5)
    test_split: float = Field(default=0.0, ge=0.0, le=0.5)
    shuffle: bool = Field(default=True)
    stratify: bool = Field(default=False)
    early_stopping: bool = Field(default=True)
    patience: int = Field(default=5, ge=1)
    restore_best_weights: bool = Field(
        default=True,
        description="If True, restore weights from the best epoch (lowest val_loss, or lowest loss if no validation split); if False, keep final epoch weights.",
    )
    seed: Optional[int] = Field(default=42, ge=0)
    resume: bool = Field(default=False)
    reset_weights: bool = Field(
        default=False,
        description="If True (and resume is False), re-initialize all model weights from scratch before training instead of continuing from saved weights.",
    )
    frozen_layers: Optional[List[str]] = None
    idec_mode: bool = Field(default=False, description="Force or enable IDEC clustering training")
    n_clusters: int = Field(default=5, ge=2, le=100, description="Number of clusters for IDEC")
    gamma: float = Field(default=0.1, ge=0.001, le=10.0, description="Clustering KLD loss weight")
    pretrain_epochs: int = Field(default=5, ge=0, le=500, description="Autoencoder pre-training epochs before IDEC clustering")
    update_interval: int = Field(default=1, ge=1, le=50, description="Target distribution P update interval in epochs")

    @model_validator(mode="after")
    def validate_split_ratios(self) -> "TrainingConfig":
        if self.val_dataset_id is not None and not str(self.val_dataset_id).strip():
            self.val_dataset_id = None
        if self.test_dataset_id is not None and not str(self.test_dataset_id).strip():
            self.test_dataset_id = None

        effective_val = 0.0 if self.val_dataset_id else self.val_split
        effective_test = 0.0 if self.test_dataset_id else self.test_split
        if self.resume and self.reset_weights:
            raise ValueError("Cannot set both resume=True and reset_weights=True.")
        if (effective_val + effective_test) >= 1.0:
            raise ValueError(
                f"val_split ({effective_val}) + test_split ({effective_test}) must be less than 1.0 "
                "so the training split is non-empty."
            )
        return self


class TrainingJobStatus(BaseModel):
    job_id: str
    model_id: str
    dataset_id: str
    status: str  # pending, running, completed, stopped, failed
    current_epoch: int = 0
    total_epochs: int = 0
    current_batch: int = 0
    total_batches: Optional[int] = None
    live_loss: Optional[float] = None
    history: Dict[str, List[float]] = Field(default_factory=dict)
    elapsed_seconds: float = 0.0
    error: Optional[str] = None
    evaluation: Optional[Dict[str, Any]] = None
    execution_device: Optional[str] = None
    gpu_used: bool = False
    gpu_device_name: Optional[str] = None
