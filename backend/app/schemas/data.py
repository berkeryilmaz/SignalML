from typing import Optional, List, Dict, Any, Union, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DatasetCreateConfig(BaseModel):
    name: str = Field(..., min_length=1)
    delimiter: str = Field(default=",")
    has_header: bool = Field(default=False)
    encoding: str = Field(default="utf-8")
    label_col: Optional[str] = None  # None, or column name/index
    numeric_cols: Optional[List[str]] = None
    exclude_cols: Optional[List[str]] = None
    schema_config: Optional[Union[str, Dict[str, Any]]] = None
    missing_strategy: Optional[str] = "zero"
    split_config: Optional[Dict[str, Any]] = None
    column_splits: Optional[Union[str, List[Dict[str, Any]]]] = None


class ColumnSchemaItem(BaseModel):
    name: str
    inferred_type: str = "numeric"  # numeric | categorical | sequence
    inferred_role: str = "input"    # id | input | output | ignore | export_only
    unique_count: int = 0
    sample_values: List[Any] = []
    locked: bool = False


class DatasetSplitColumnRequest(BaseModel):
    source_col: Optional[str] = None
    delimiter: Optional[str] = "_"
    use_regex: bool = False
    targets: Optional[List[Any]] = None
    new_columns: Optional[List[Any]] = None
    keep_source: bool = True
    export_only: bool = True
    rule: Optional[Dict[str, Any]] = None
    offset: int = Field(default=0, ge=0)
    max_rows: int = Field(default=10, ge=1, le=200)


class ExtraColumnRoleUpdate(BaseModel):
    column_name: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)  # export_only | ignore
    offset: int = Field(default=0, ge=0)
    max_rows: int = Field(default=10, ge=1, le=200)


class DatasetSplitRequest(BaseModel):
    test_size: float = Field(default=0.2, ge=0.0, le=0.9)
    val_size: float = Field(default=0.0, ge=0.0, le=0.9)
    seed: Optional[int] = Field(default=42, ge=0)
    shuffle: bool = Field(default=True)
    stratify: bool = Field(default=False)
    name_prefix: Optional[str] = None

    @model_validator(mode="after")
    def validate_ratios(self) -> "DatasetSplitRequest":
        total_holdout = self.test_size + self.val_size
        if total_holdout <= 0.0:
            raise ValueError("At least one of test_size or val_size must be greater than 0.0.")
        if total_holdout >= 1.0:
            raise ValueError(
                f"test_size ({self.test_size}) + val_size ({self.val_size}) must be less than 1.0."
            )
        return self


class DatasetBalanceRequest(BaseModel):
    balance_columns: List[str] = Field(..., min_length=1)
    strategy: str = Field(default="undersample")
    target_count: Optional[int] = Field(default=None, ge=1)
    seed: Optional[int] = Field(default=42, ge=0)
    noise_std: float = Field(default=0.01, ge=0.0, le=1.0)
    k_neighbors: int = Field(default=5, ge=1, le=50)
    shuffle: bool = Field(default=True)
    name: Optional[str] = None

    @model_validator(mode="after")
    def validate_balance_request(self) -> "DatasetBalanceRequest":
        valid_strategies = ("undersample", "oversample", "hybrid", "signal_jitter", "smote")
        strat = (self.strategy or "").strip().lower()
        if strat not in valid_strategies:
            raise ValueError(
                f"Invalid balance strategy '{self.strategy}'. Must be one of: {', '.join(valid_strategies)}."
            )
        self.strategy = strat
        cleaned_cols = [str(c).strip() for c in self.balance_columns if str(c).strip()]
        if not cleaned_cols:
            raise ValueError("At least one non-empty balance column must be specified.")
        self.balance_columns = cleaned_cols
        return self


class DatasetShuffleRequest(BaseModel):
    n_shuffles: int = Field(default=1, ge=1, le=10000)
    seed: Optional[int] = Field(default=42, ge=0)
    mode: Literal["full", "within_groups", "block"] = "full"
    group_by: Optional[str] = None
    shuffle_group_order: bool = False
    block_size: int = Field(default=10, ge=2, le=100000)
    shuffle_within_blocks: bool = False
    preserve_head: int = Field(default=0, ge=0)
    preserve_tail: int = Field(default=0, ge=0)
    avoid_identity: bool = False
    name: Optional[str] = None


class SequenceGroupSuggestion(BaseModel):
    name: str
    pattern: str
    columns: List[str]
    count: int
    channel_name: Optional[str] = None
    prefix: Optional[str] = None


class DatasetUpdateConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: Optional[str] = None
    schema_config: Optional[Union[str, Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None


class DatasetPreview(BaseModel):
    dataset_id: str
    name: str
    row_count: int
    num_rows: Optional[int] = None
    total_rows: Optional[int] = None
    col_count: int
    num_cols: Optional[int] = None
    total_cols: Optional[int] = None
    columns: List[str]
    preview_rows: List[List[Any]]
    summary_stats: Dict[str, Any]
    missing_count: int
    has_header: bool
    label_col: Optional[str] = None
    offset: int = 0
    max_rows: int = 10
    preview_labels: Optional[List[Any]] = None
    excluded_columns: Optional[List[str]] = None
    missing_strategy: Optional[str] = "zero"
    seq_shape: Optional[List[int]] = None
    tabular_shape: Optional[List[int]] = None
    task_type: Optional[str] = None
    has_labels: Optional[bool] = None
    schema_config: Optional[Dict[str, Any]] = None
    sample_waveforms: Optional[List[Dict[str, Any]]] = None
    export_only_columns: Optional[List[str]] = None


class RawPreviewRequest(BaseModel):
    file_path: str
    delimiter: str = ","
    has_header: bool = False
    encoding: str = "utf-8"
    offset: int = 0
    max_rows: int = 10
    exclude_cols: Optional[List[str]] = None
    label_col: Optional[str] = None
    transpose: bool = False
    column_splits: Optional[List[Dict[str, Any]]] = None


class DataFolderItem(BaseModel):
    name: str
    rel_path: str
    is_dir: bool
    size_bytes: int
    extension: str
