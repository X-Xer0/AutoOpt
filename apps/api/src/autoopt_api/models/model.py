import enum
import uuid
from datetime import UTC, datetime

from sqlmodel import JSON, Column, Field, SQLModel


class ModelStatus(enum.StrEnum):
    PENDING_VALIDATION = "PENDING_VALIDATION"
    VALID = "VALID"
    INVALID = "INVALID"


class ModelSource(enum.StrEnum):
    HF_HUB = "hf_hub"
    LOCAL_UPLOAD = "local_upload"


class DatasetSource(enum.StrEnum):
    HF_HUB = "hf_hub"
    CSV_UPLOAD = "csv_upload"
    BUILTIN_DEMO = "builtin_demo"


class DatasetStatus(enum.StrEnum):
    PENDING_VALIDATION = "PENDING_VALIDATION"
    VALID = "VALID"
    INVALID = "INVALID"


class JobStatus(enum.StrEnum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    DOWNLOADING = "DOWNLOADING"
    PROFILING = "PROFILING"
    BASELINE_BENCHMARKING = "BASELINE_BENCHMARKING"
    PLANNING = "PLANNING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    EXPORTING = "EXPORTING"
    COMPLETED = "COMPLETED"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"


class CandidateStatus(enum.StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    EXPORTING = "EXPORTING"
    COMPLETED = "COMPLETED"
    FAILED_CONSTRAINT = "FAILED_CONSTRAINT"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SearchMode(enum.StrEnum):
    PRESET = "preset"
    AUTOMATIC = "automatic"


class ObjectiveType(enum.StrEnum):
    SMALLEST = "smallest"
    FASTEST = "fastest"
    LOWEST_MEMORY = "lowest_memory"
    BEST_QUALITY_UNDER_LIMIT = "best_quality_under_limit"
    BALANCED = "balanced"


class ExportFormat(enum.StrEnum):
    PYTORCH_SAFETENSORS = "pytorch_safetensors"
    ONNX = "onnx"


class ArtifactKind(enum.StrEnum):
    MODEL_WEIGHTS = "model_weights"
    ONNX_EXPORT = "onnx_export"
    MANIFEST_JSON = "manifest_json"
    LOGS_BUNDLE = "logs_bundle"


class Severity(enum.StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Model(SQLModel, table=True):
    __tablename__ = "models"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    hf_model_id: str = Field(index=True)
    revision: str = Field(default="main")
    task_type: str = Field(default="sequence_classification")
    architecture: str = Field(default="")
    label_map: dict = Field(sa_column=Column(JSON), default_factory=dict)
    num_parameters: int = Field(default=0)
    license: str | None = Field(default=None)
    source: ModelSource = Field(default=ModelSource.HF_HUB)
    status: ModelStatus = Field(default=ModelStatus.PENDING_VALIDATION)
    validation_error: str | None = Field(default=None)
    checksum: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    owner_id: str | None = Field(default=None)


class Dataset(SQLModel, table=True):
    __tablename__ = "datasets"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    name: str = Field(default="")
    source: DatasetSource = Field(default=DatasetSource.HF_HUB)
    hf_dataset_id: str | None = Field(default=None)
    hf_config: str | None = Field(default=None)
    file_path: str | None = Field(default=None)
    text_column: str = Field(default="text")
    text_pair_column: str | None = Field(default=None)
    label_column: str = Field(default="label")
    label_mapping: dict = Field(sa_column=Column(JSON), default_factory=dict)
    splits: dict = Field(sa_column=Column(JSON), default_factory=dict)
    max_sequence_length: int = Field(default=128)
    sampling_limit: int | None = Field(default=None)
    calibration_subset_size: int | None = Field(default=None)
    random_seed: int = Field(default=42)
    status: DatasetStatus = Field(default=DatasetStatus.PENDING_VALIDATION)
    validation_error: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    owner_id: str | None = Field(default=None)


class HardwareProfile(SQLModel, table=True):
    __tablename__ = "hardware_profiles"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    name: str = Field(default="")
    cpu_model: str = Field(default="")
    cpu_cores: int = Field(default=0)
    ram_mb: int = Field(default=0)
    has_gpu: bool = Field(default=False)
    gpu_model: str | None = Field(default=None)
    vram_mb: int | None = Field(default=None)
    detected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    is_auto_detected: bool = Field(default=False)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    owner_id: str | None = Field(default=None)


class OptimizationJob(SQLModel, table=True):
    __tablename__ = "optimization_jobs"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    model_id: str = Field(foreign_key="models.id")
    dataset_id: str = Field(foreign_key="datasets.id")
    hardware_profile_id: str = Field(foreign_key="hardware_profiles.id")
    objective: ObjectiveType = Field(default=ObjectiveType.BALANCED)
    constraints: dict = Field(sa_column=Column(JSON), default_factory=dict)
    technique_selection: dict = Field(sa_column=Column(JSON), default_factory=dict)
    experiment_budget: dict = Field(sa_column=Column(JSON), default_factory=dict)
    search_mode: SearchMode = Field(default=SearchMode.PRESET)
    status: JobStatus = Field(default=JobStatus.CREATED)
    cancel_requested: bool = Field(default=False)
    recommended_candidate_id: str | None = Field(default=None)
    recommendation_explanation: str | None = Field(default=None)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)
    autoopt_git_commit: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    owner_id: str | None = Field(default=None)


class CandidateRun(SQLModel, table=True):
    __tablename__ = "candidate_runs"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    job_id: str = Field(foreign_key="optimization_jobs.id")
    pipeline_spec: dict = Field(sa_column=Column(JSON), default_factory=dict)
    plugin_ids: list = Field(sa_column=Column(JSON), default_factory=list)
    status: CandidateStatus = Field(default=CandidateStatus.QUEUED)
    failure_reason: str | None = Field(default=None)
    is_baseline: bool = Field(default=False)
    hyperparameters: dict = Field(sa_column=Column(JSON), default_factory=dict)
    optuna_trial_number: int | None = Field(default=None)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class OptimizationStep(SQLModel, table=True):
    __tablename__ = "optimization_steps"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    candidate_id: str = Field(foreign_key="candidate_runs.id")
    step_name: str = Field(default="")
    sequence_index: int = Field(default=0)
    progress_pct: float | None = Field(default=None)
    message: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Metric(SQLModel, table=True):
    __tablename__ = "metrics"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    candidate_id: str = Field(foreign_key="candidate_runs.id")
    task_metric_name: str = Field(default="accuracy")
    task_metric_value: float = Field(default=0.0)
    f1_macro: float | None = Field(default=None)
    quality_retention_pct: float | None = Field(default=None)
    model_size_bytes: int = Field(default=0)
    total_params: int = Field(default=0)
    nonzero_params: int | None = Field(default=None)
    sparsity_pct: float | None = Field(default=None)
    cold_start_latency_ms: float = Field(default=0.0)
    p50_latency_ms: float = Field(default=0.0)
    p95_latency_ms: float = Field(default=0.0)
    throughput_samples_per_sec: float = Field(default=0.0)
    peak_ram_mb: float = Field(default=0.0)
    peak_vram_mb: float | None = Field(default=None)
    export_format: ExportFormat = Field(default=ExportFormat.PYTORCH_SAFETENSORS)
    runtime_backend: str = Field(default="torch-cpu")
    optimization_duration_sec: float = Field(default=0.0)
    training_duration_sec: float | None = Field(default=None)
    measured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Artifact(SQLModel, table=True):
    __tablename__ = "artifacts"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    candidate_id: str = Field(foreign_key="candidate_runs.id")
    kind: ArtifactKind = Field(default=ArtifactKind.MODEL_WEIGHTS)
    storage_path: str = Field(default="")
    size_bytes: int = Field(default=0)
    checksum_sha256: str = Field(default="")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Log(SQLModel, table=True):
    __tablename__ = "logs"

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    job_id: str | None = Field(default=None)
    candidate_id: str | None = Field(default=None)
    correlation_id: str = Field(default="")
    severity: Severity = Field(default=Severity.INFO)
    message: str = Field(default="")
    worker_identity: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC), index=True)
