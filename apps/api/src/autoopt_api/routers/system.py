import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path

import anyio
from autoopt_ml.benchmark.system_probe import probe_system
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, func, select

from ..config import settings
from ..deps import auth_enabled, check_owner, get_current_user, get_db
from ..models.model import (
    Artifact,
    CandidateRun,
    CandidateStatus,
    Dataset,
    DatasetStatus,
    HardwareProfile,
    JobStatus,
    Log,
    Metric,
    Model,
    ModelStatus,
    ObjectiveType,
    OptimizationJob,
    SearchMode,
)
from ..services.model_validation import get_model as svc_get_model
from ..services.model_validation import register_model_from_hub

router = APIRouter()

_HF_ID_RE = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})?$"
_REVISION_RE = r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,127}$"

TERMINAL_JOB_STATUSES = {
    JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED,
    JobStatus.PARTIALLY_COMPLETED,
}


class RegisterModelIn(BaseModel):
    hf_model_id: str = Field(pattern=_HF_ID_RE)
    revision: str = Field(default="main", pattern=_REVISION_RE)


class RegisterDatasetIn(BaseModel):
    name: str | None = None
    hf_dataset_id: str | None = Field(default=None, pattern=_HF_ID_RE)
    hf_config: str | None = None
    text_column: str = "sentence"
    label_column: str = "label"
    max_sequence_length: int = Field(default=128, ge=1, le=8192)
    sampling_limit: int | None = Field(default=None, ge=1, le=10_000_000)


class HardwareProfileIn(BaseModel):
    name: str = "Custom Profile"
    cpu_model: str = "unknown"
    cpu_cores: int = Field(default=1, ge=0, le=1024)
    ram_mb: int = Field(default=1024, ge=0, le=10_000_000)
    has_gpu: bool = False
    gpu_model: str | None = None
    vram_mb: int | None = None


class ExperimentBudgetIn(BaseModel):
    max_candidates: int = Field(default=7, ge=1, le=20)
    max_wallclock_minutes: int = Field(default=30, ge=1, le=1440)


class JobCreateIn(BaseModel):
    model_id: str
    dataset_id: str
    hardware_profile_id: str
    objective: str = "balanced"
    constraints: dict = Field(default_factory=dict)
    experiment_budget: ExperimentBudgetIn = Field(default_factory=ExperimentBudgetIn)
    search_mode: str = "preset"


class PreviewIn(BaseModel):
    max_candidates: int = Field(default=7, ge=1, le=20)


def _plugin_availability() -> list[dict]:
    specs = [
        ("baseline", "Baseline", "autoopt_ml.plugins.baseline", "BaselinePlugin"),
        (
            "dynamic_int8", "Dynamic INT8 (PyTorch)",
            "autoopt_ml.plugins.quant_dynamic_int8", "DynamicInt8Plugin",
        ),
        ("onnx_int8", "ONNX INT8", "autoopt_ml.plugins.quant_onnx_int8", "OnnxInt8Plugin"),
        (
            "distillation", "Knowledge Distillation",
            "autoopt_ml.plugins.distillation", "DistillationPlugin",
        ),
        (
            "attention_head_pruning", "Attention Head Pruning",
            "autoopt_ml.plugins.prune_attention_heads",
            "AttentionHeadPruningPlugin",
        ),
        ("combined", "Combined Pipeline", "autoopt_ml.plugins.combined", "CombinedPipelinePlugin"),
    ]
    out = []
    for pid, pname, mod_path, cls_name in specs:
        available = False
        try:
            import importlib

            cls = getattr(importlib.import_module(mod_path), cls_name)
            available = bool(cls().is_available())
        except Exception:  # noqa: BLE001
            available = False
        out.append({"id": pid, "name": pname, "available": available})
    return out


def _get_job_or_404(db: Session, job_id: str, user: str) -> OptimizationJob:
    job = db.get(OptimizationJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    check_owner(job.owner_id, user)
    return job


def _dispatch_job(job_id: str) -> None:
    """Single execution path: enqueue to RQ; thread fallback only if the
    enqueue failed and the in-process fallback is enabled (dev/demo)."""
    enqueued = False
    try:
        from ..queue.rq_client import enqueue_job

        enqueued = bool(enqueue_job(job_id))
    except Exception:  # noqa: BLE001
        enqueued = False
    if enqueued:
        return
    if not settings.allow_inprocess_fallback:
        raise HTTPException(
            status_code=503, detail="Job queue unavailable and in-process fallback disabled"
        )

    def _run() -> None:
        try:
            from autoopt_worker.orchestrator import execute_job_wrapper

            execute_job_wrapper(job_id, settings.database_url)
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_run, daemon=True).start()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/system/capabilities")
async def system_capabilities(db: Session = Depends(get_db)):
    caps = probe_system()

    caps["models_registered"] = db.exec(select(func.count(Model.id))).one()  # type: ignore[arg-type]
    caps["datasets_registered"] = db.exec(select(func.count(Dataset.id))).one()  # type: ignore[arg-type]
    caps["jobs_total"] = db.exec(select(func.count(OptimizationJob.id))).one()  # type: ignore[arg-type]
    caps["jobs_running"] = db.exec(
        select(func.count(OptimizationJob.id)).where(  # type: ignore[arg-type]
            OptimizationJob.status.in_([  # type: ignore[attr-defined]
                JobStatus.RUNNING, JobStatus.QUEUED, JobStatus.EVALUATING,
                JobStatus.BASELINE_BENCHMARKING, JobStatus.PLANNING,
            ])
        )
    ).one()

    caps["plugins_available"] = _plugin_availability()

    return caps



@router.post("/models", status_code=201)
async def register_model(
    body: RegisterModelIn,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    try:
        model = await anyio.to_thread.run_sync(
            lambda: register_model_from_hub(
                db,
                hf_model_id=body.hf_model_id,
                revision=body.revision,
                owner_id=user,
            )
        )
        return model.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/models")
async def list_models(
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    stmt = select(Model)
    if status:
        stmt = stmt.where(Model.status == status)
    if auth_enabled():
        stmt = stmt.where(Model.owner_id == user)
    stmt = stmt.order_by(Model.created_at.desc()).offset(offset).limit(limit)  # type: ignore[attr-defined]
    return [m.model_dump() for m in db.exec(stmt).all()]


@router.get("/models/{model_id}")
async def get_model(
    model_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    model = svc_get_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    check_owner(model.owner_id, user)
    return model.model_dump()


@router.get("/models/{model_id}/compatibility")
async def model_compatibility(
    model_id: str,
    technique: str | None = Query(None),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    model = svc_get_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    check_owner(model.owner_id, user)
    available = {p["id"]: p["available"] for p in _plugin_availability()}
    techniques = [t for t, ok in available.items() if ok] or list(available)
    if technique:
        return {
            "model_id": model_id,
            "compatible": bool(available.get(technique)),
            "techniques": techniques,
        }
    return {"model_id": model_id, "compatible": True, "techniques": techniques}


@router.delete("/models/{model_id}", status_code=204)
async def delete_model(
    model_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    model = svc_get_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    check_owner(model.owner_id, user)
    referenced = db.exec(
        select(func.count(OptimizationJob.id)).where(  # type: ignore[arg-type]
            OptimizationJob.model_id == model_id,
            OptimizationJob.status.notin_(list(TERMINAL_JOB_STATUSES)),  # type: ignore[attr-defined]
        )
    ).one()
    if referenced:
        raise HTTPException(status_code=409, detail="Model is referenced by an active job")
    db.delete(model)
    db.commit()


async def _stream_upload_capped(
    upload: UploadFile, dest_path: str, cap_bytes: int
) -> tuple[int, str]:
    """Stream an upload to disk, hashing as we go; abort past the cap."""
    hasher = hashlib.sha256()
    size = 0
    with open(dest_path, "wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > cap_bytes:
                raise HTTPException(
                    status_code=400,
                    detail=f"File exceeds {cap_bytes // (1024 * 1024)}MB limit",
                )
            hasher.update(chunk)
            out.write(chunk)
    return size, hasher.hexdigest()


def _validate_safetensors_header(path: str) -> int:
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt") as handle:
            return len(list(handle.keys()))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=400, detail=f"Invalid .safetensors file: {e}"
        ) from e


@router.post("/models/upload", status_code=201)
async def upload_model(
    name: str = "uploaded-model",
    file: UploadFile = File(...),
    config_file: UploadFile | None = File(None),
    tokenizer_file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    safe_name = Path(file.filename or "").name
    if not safe_name.endswith(".safetensors") or not re.fullmatch(
        r"[A-Za-z0-9._-]+", safe_name
    ):
        raise HTTPException(
            status_code=400,
            detail="Only .safetensors model files with a plain filename are accepted",
        )
    if len(name) > 255 or "/" in name or "\\" in name:
        raise HTTPException(status_code=400, detail="Invalid model name")

    model_id = str(uuid.uuid4())
    tmp_paths: list[str] = []
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".safetensors", delete=False
        ) as tmp:
            tmp_paths.append(tmp.name)
            weights_path = tmp.name
        _, checksum = await _stream_upload_capped(
            file, weights_path, settings.max_upload_mb * 1024 * 1024
        )
        num_tensors = _validate_safetensors_header(weights_path)

        cfg_bytes: bytes | None = None
        tok_bytes: bytes | None = None
        architecture = "uploaded"
        label_map: dict = {"0": "LABEL_0", "1": "LABEL_1"}
        if config_file is not None:
            raw = await config_file.read(11 * 1024 * 1024)
            if len(raw) > 10 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="config.json exceeds 10MB limit")
            try:
                cfg = json.loads(raw)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(
                    status_code=400, detail=f"Invalid config.json: {e}"
                ) from e
            from autoopt_ml.security.model_allowlist import is_architecture_allowed

            model_type = str(cfg.get("model_type", "") or "")
            if not is_architecture_allowed(model_type):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model type '{model_type}' is not in the allowed list",
                )
            architecture = str(cfg.get("architectures", [model_type])[0])
            cfg_bytes = raw
        if tokenizer_file is not None:
            tok_bytes = await tokenizer_file.read(11 * 1024 * 1024)
            if len(tok_bytes) > 10 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="tokenizer.json exceeds 10MB limit")

        if settings.use_s3:
            from autoopt_ml.export.artifact_store import ArtifactStore, S3Backend

            store = ArtifactStore(
                S3Backend(
                    endpoint_url=settings.r2_endpoint_url,
                    access_key=settings.r2_access_key,
                    secret_key=settings.r2_secret_key,
                    bucket=settings.r2_bucket,
                )
            )
            store.store(weights_path, f"uploads/{model_id}/{model_id}.safetensors")
            for fname, data in (("config.json", cfg_bytes), ("tokenizer.json", tok_bytes)):
                if data:
                    with tempfile.NamedTemporaryFile(
                        suffix=".json", delete=False
                    ) as tmp:
                        tmp.write(data)
                        tmp_paths.append(tmp.name)
                        side_path = tmp.name
                    store.store(side_path, f"uploads/{model_id}/{fname}")
        else:
            base = Path(settings.artifact_store_path).resolve()
            upload_dir = (base / "uploads" / model_id).resolve()
            if not upload_dir.is_relative_to(base):
                raise HTTPException(status_code=400, detail="Invalid upload path")
            upload_dir.mkdir(parents=True, exist_ok=True)
            dest = upload_dir / f"{model_id}.safetensors"
            os.replace(weights_path, dest)
            tmp_paths.remove(weights_path)
            if cfg_bytes:
                (upload_dir / "config.json").write_bytes(cfg_bytes)
            if tok_bytes:
                (upload_dir / "tokenizer.json").write_bytes(tok_bytes)
    finally:
        for p in tmp_paths:
            try:
                os.unlink(p)
            except OSError:
                pass

    from ..models.model import ModelSource

    model = Model(
        id=model_id,
        hf_model_id=name,
        revision="upload",
        task_type="sequence_classification",
        architecture=architecture,
        label_map=label_map,
        num_parameters=0,
        source=ModelSource.LOCAL_UPLOAD  # type: ignore[arg-type]
        if hasattr(ModelSource, "LOCAL_UPLOAD")
        else "local_upload",
        status=ModelStatus.VALID,
        checksum=checksum,
        owner_id=user,
    )
    _ = num_tensors  # header validated above; tensor count not persisted
    db.add(model)
    db.commit()
    db.refresh(model)
    return model.model_dump()



@router.post("/datasets", status_code=201)
async def register_dataset(
    body: RegisterDatasetIn,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    ds = Dataset(
        name=body.name or body.hf_dataset_id or "unnamed",
        hf_dataset_id=body.hf_dataset_id,
        hf_config=body.hf_config,
        text_column=body.text_column,
        label_column=body.label_column,
        max_sequence_length=body.max_sequence_length,
        sampling_limit=body.sampling_limit,
        status=DatasetStatus.VALID,
        owner_id=user,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return ds.model_dump()


@router.get("/datasets")
async def list_datasets(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    stmt = select(Dataset)
    if auth_enabled():
        stmt = stmt.where(Dataset.owner_id == user)
    stmt = stmt.order_by(Dataset.created_at.desc()).offset(offset).limit(limit)  # type: ignore[attr-defined]
    return [d.model_dump() for d in db.exec(stmt).all()]


@router.get("/datasets/{dataset_id}")
async def get_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    check_owner(ds.owner_id, user)
    return ds.model_dump()


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    check_owner(ds.owner_id, user)
    referenced = db.exec(
        select(func.count(OptimizationJob.id)).where(  # type: ignore[arg-type]
            OptimizationJob.dataset_id == dataset_id,
            OptimizationJob.status.notin_(list(TERMINAL_JOB_STATUSES)),  # type: ignore[attr-defined]
        )
    ).one()
    if referenced:
        raise HTTPException(status_code=409, detail="Dataset is referenced by an active job")
    db.delete(ds)
    db.commit()



@router.get("/hardware-profiles")
async def list_hardware_profiles(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    stmt = select(HardwareProfile)
    if auth_enabled():
        stmt = stmt.where(HardwareProfile.owner_id == user)
    stmt = stmt.order_by(HardwareProfile.created_at.desc()).offset(offset).limit(limit)  # type: ignore[attr-defined]
    profiles = db.exec(stmt).all()
    return [p.model_dump() for p in profiles]


@router.post("/hardware-profiles", status_code=201)
async def create_hardware_profile(
    body: HardwareProfileIn,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    hw = HardwareProfile(
        name=body.name,
        cpu_model=body.cpu_model,
        cpu_cores=body.cpu_cores,
        ram_mb=body.ram_mb,
        has_gpu=body.has_gpu,
        gpu_model=body.gpu_model,
        vram_mb=body.vram_mb,
        is_auto_detected=False,
        owner_id=user,
    )
    db.add(hw)
    db.commit()
    db.refresh(hw)
    return hw.model_dump()



@router.post("/jobs/preview")
async def preview_job(body: PreviewIn, db: Session = Depends(get_db)):
    from autoopt_ml.planner.compatibility import generate_preset_candidates
    candidates = generate_preset_candidates(max_candidates=body.max_candidates)
    return {
        "candidates": [
            {
                "name": "Baseline (no optimization)",
                "steps": [s.plugin_id for s in c.steps] if c.steps else [],
                "source": c.source,
                "description": "Reference measurement with no changes."
            } if not c.steps else
            {
                "name": " → ".join(s.plugin_id.replace("_", " ").title() for s in c.steps),
                "steps": [s.plugin_id for s in c.steps],
                "source": c.source,
                "description": "Applies " + ", then ".join(s.plugin_id for s in c.steps) + "."
            }
            for c in candidates
        ],
        "total": len(candidates),
    }


@router.post("/jobs", status_code=201)
async def create_job(
    body: JobCreateIn,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    model = db.get(Model, body.model_id)
    if not model:
        raise HTTPException(status_code=404, detail="model_id not found")
    check_owner(model.owner_id, user)
    dataset = db.get(Dataset, body.dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="dataset_id not found")
    check_owner(dataset.owner_id, user)
    hw = db.get(HardwareProfile, body.hardware_profile_id)
    if not hw:
        raise HTTPException(status_code=404, detail="hardware_profile_id not found")
    check_owner(hw.owner_id, user)

    allowed_objectives = {
        "smallest", "fastest", "best_quality_under_limit",
        "lowest_memory", "balanced",
    }
    if body.objective not in allowed_objectives:
        raise HTTPException(
            status_code=400,
            detail=f"objective must be one of {sorted(allowed_objectives)}",
        )
    if body.search_mode not in {"preset", "automatic"}:
        raise HTTPException(status_code=400, detail="search_mode must be 'preset' or 'automatic'")

    from autoopt_ml.planner.compatibility import generate_preset_candidates

    budget = body.experiment_budget.model_dump()
    presets = generate_preset_candidates(max_candidates=budget["max_candidates"])
    if not presets:
        raise HTTPException(status_code=400, detail="No candidates could be generated")

    # One transaction: job + candidates commit together or not at all.
    job = OptimizationJob(
        model_id=body.model_id,
        dataset_id=body.dataset_id,
        hardware_profile_id=body.hardware_profile_id,
        objective=ObjectiveType(body.objective),
        constraints=body.constraints,
        experiment_budget=budget,
        search_mode=SearchMode(body.search_mode),
        status=JobStatus.QUEUED,
        owner_id=user,
    )
    db.add(job)
    db.flush()
    for spec in presets:
        db.add(
            CandidateRun(
                job_id=job.id,
                pipeline_spec={
                    "steps": [
                        {"plugin_id": s.plugin_id, "params": s.params} for s in spec.steps
                    ],
                    "source": spec.source,
                },
                plugin_ids=[s.plugin_id for s in spec.steps],
                is_baseline=(len(spec.steps) == 0),
            )
        )
    db.commit()
    db.refresh(job)

    _dispatch_job(job.id)
    return job.model_dump()


@router.get("/jobs")
async def list_jobs(
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    stmt = select(OptimizationJob).order_by(OptimizationJob.created_at.desc())  # type: ignore[attr-defined]
    if status:
        stmt = stmt.where(OptimizationJob.status == status)
    if auth_enabled():
        stmt = stmt.where(OptimizationJob.owner_id == user)
    stmt = stmt.offset(offset).limit(limit)
    jobs = db.exec(stmt).all()
    counts = {
        row[0]: row[1]
        for row in db.exec(
            select(CandidateRun.job_id, func.count(CandidateRun.id))  # type: ignore[arg-type]
            .where(CandidateRun.job_id.in_([j.id for j in jobs]))  # type: ignore[attr-defined]
            .group_by(CandidateRun.job_id)
        ).all()
    } if jobs else {}
    result = []
    for j in jobs:
        d = j.model_dump()
        d["candidate_count"] = counts.get(j.id, 0)
        result.append(d)
    return result


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    job = _get_job_or_404(db, job_id, user)
    d = job.model_dump()
    d["candidates"] = [
        c.model_dump() for c in db.exec(
            select(CandidateRun).where(CandidateRun.job_id == job_id)
        ).all()
    ]
    return d


@router.post("/jobs/{job_id}/cancel", status_code=202)
async def cancel_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    job = _get_job_or_404(db, job_id, user)
    if job.status in TERMINAL_JOB_STATUSES or job.status == JobStatus.CANCELLING:
        raise HTTPException(
            status_code=409, detail="Job is already in a terminal or cancelling state"
        )
    from ..services.state_machine import transition_job

    job.cancel_requested = True
    try:
        job.status = transition_job(job.status, JobStatus.CANCELLING)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    db.commit()
    return {"status": "cancelling", "job_id": job_id}


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    job = _get_job_or_404(db, job_id, user)
    if job.status not in TERMINAL_JOB_STATUSES:
        raise HTTPException(status_code=409, detail="Cannot delete an active job. Cancel it first.")
    # Cascade child rows + artifact files explicitly (FKs have no ondelete).
    candidates = db.exec(
        select(CandidateRun).where(CandidateRun.job_id == job_id)
    ).all()
    for c in candidates:
        for art in db.exec(select(Artifact).where(Artifact.candidate_id == c.id)).all():
            if not settings.use_s3 and art.storage_path:
                try:
                    Path(art.storage_path).unlink(missing_ok=True)
                except OSError:
                    pass
            db.delete(art)
        for m in db.exec(select(Metric).where(Metric.candidate_id == c.id)).all():
            db.delete(m)
        db.delete(c)
    for lg in db.exec(select(Log).where(Log.job_id == job_id)).all():
        db.delete(lg)
    db.delete(job)
    db.commit()


@router.get("/jobs/{job_id}/recommendation")
async def get_recommendation(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    job = _get_job_or_404(db, job_id, user)
    if job.status not in [JobStatus.COMPLETED, JobStatus.PARTIALLY_COMPLETED]:
        raise HTTPException(status_code=409, detail="Job not yet completed")
    return {
        "recommended_candidate_id": job.recommended_candidate_id,
        "explanation": job.recommendation_explanation or "No recommendation available yet.",
    }


@router.get("/jobs/{job_id}/metrics")
async def get_job_metrics(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    _get_job_or_404(db, job_id, user)
    candidates = db.exec(
        select(CandidateRun).where(CandidateRun.job_id == job_id)
    ).all()
    metrics = {
        m.candidate_id: m
        for m in db.exec(
            select(Metric).where(
                Metric.candidate_id.in_([c.id for c in candidates])  # type: ignore[attr-defined]
            )
        ).all()
    } if candidates else {}
    result = []
    for c in candidates:
        metric = metrics.get(c.id)
        result.append({
            "candidate_id": c.id,
            "plugin_ids": c.plugin_ids,
            "status": c.status.value if hasattr(c.status, "value") else str(c.status),
            "is_baseline": c.is_baseline,
            "failure_reason": c.failure_reason,
            "metric": metric.model_dump() if metric else None,
        })
    return result


@router.get("/jobs/{job_id}/pareto")
async def get_pareto(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    _get_job_or_404(db, job_id, user)
    from autoopt_ml.planner.pareto import MetricVector, compute_pareto_frontier
    candidates = db.exec(
        select(CandidateRun).where(
            CandidateRun.job_id == job_id,
            CandidateRun.status == CandidateStatus.COMPLETED,
        )
    ).all()
    metrics = {
        m.candidate_id: m
        for m in db.exec(
            select(Metric).where(
                Metric.candidate_id.in_([c.id for c in candidates])  # type: ignore[attr-defined]
            )
        ).all()
    } if candidates else {}
    vectors = []
    for c in candidates:
        m = metrics.get(c.id)
        if m:
            vectors.append(MetricVector(
                candidate_id=c.id,
                quality=m.task_metric_value or 0,
                size_mb=m.model_size_bytes / (1024 * 1024),
                p95_latency_ms=m.p95_latency_ms,
                peak_ram_mb=m.peak_ram_mb,
                throughput=m.throughput_samples_per_sec,
            ))
    pareto = compute_pareto_frontier(vectors)
    return {"pareto_candidate_ids": pareto, "total_candidates": len(vectors)}


@router.get("/jobs/{job_id}/candidates")
async def get_job_candidates(
    job_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    _get_job_or_404(db, job_id, user)
    candidates = db.exec(
        select(CandidateRun).where(CandidateRun.job_id == job_id)
    ).all()
    return [c.model_dump() for c in candidates]


def _get_candidate_or_404(
    db: Session, candidate_id: str, user: str
) -> CandidateRun:
    c = db.get(CandidateRun, candidate_id)
    if not c:
        raise HTTPException(status_code=404, detail="Candidate not found")
    _get_job_or_404(db, c.job_id, user)
    return c


@router.get("/candidates/{candidate_id}")
async def get_candidate(
    candidate_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    c = _get_candidate_or_404(db, candidate_id, user)
    return c.model_dump()


@router.post("/candidates/{candidate_id}/retry", status_code=201)
async def retry_candidate(
    candidate_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    original = _get_candidate_or_404(db, candidate_id, user)
    if original.status not in {
        CandidateStatus.FAILED, CandidateStatus.FAILED_CONSTRAINT, CandidateStatus.CANCELLED,
    }:
        raise HTTPException(
            status_code=409, detail="Only failed or cancelled candidates can be retried"
        )
    parent = _get_job_or_404(db, original.job_id, user)
    if parent.status in TERMINAL_JOB_STATUSES:
        raise HTTPException(status_code=409, detail="Parent job is already terminal")
    new_c = CandidateRun(
        job_id=original.job_id,
        pipeline_spec=original.pipeline_spec,
        plugin_ids=original.plugin_ids,
        is_baseline=original.is_baseline,
        status=CandidateStatus.QUEUED,
    )
    db.add(new_c)
    db.commit()
    db.refresh(new_c)
    _dispatch_job(original.job_id)
    return new_c.model_dump()


@router.get("/candidates/{candidate_id}/manifest")
async def get_manifest(
    candidate_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    c = _get_candidate_or_404(db, candidate_id, user)
    metric = db.exec(select(Metric).where(Metric.candidate_id == candidate_id)).first()
    return {
        "candidate_id": candidate_id,
        "pipeline": c.pipeline_spec,
        "plugins": c.plugin_ids,
        "hyperparameters": c.hyperparameters,
        "status": str(c.status),
        "metrics": metric.model_dump() if metric else None,
        "autoopt_version": "0.1.0",
    }


def _artifact_or_404(
    db: Session, artifact_id: str, user: str
) -> Artifact:
    a = db.get(Artifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Artifact not found")
    _get_candidate_or_404(db, a.candidate_id, user)
    return a


def _local_artifact_path(storage_path: str) -> Path:
    base = Path(settings.artifact_store_path).resolve()
    p = Path(storage_path).resolve()
    if not p.is_relative_to(base):
        raise HTTPException(status_code=404, detail="Artifact file not found on disk")
    if not p.exists():
        raise HTTPException(status_code=404, detail="Artifact file not found on disk")
    return p


def _s3_store():
    from autoopt_ml.export.artifact_store import ArtifactStore, S3Backend

    return ArtifactStore(
        S3Backend(
            endpoint_url=settings.r2_endpoint_url,
            access_key=settings.r2_access_key,
            secret_key=settings.r2_secret_key,
            bucket=settings.r2_bucket,
        )
    )


@router.get("/artifacts/{artifact_id}")
async def get_artifact(
    artifact_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    a = _artifact_or_404(db, artifact_id, user)
    data = a.model_dump()
    data.pop("storage_path", None)
    return data


@router.get("/artifacts/{artifact_id}/download")
async def download_artifact(
    artifact_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    a = _artifact_or_404(db, artifact_id, user)
    if settings.use_s3:
        if not a.storage_path.startswith(("jobs/", "uploads/")):
            raise HTTPException(status_code=404, detail="Artifact not found")
        return RedirectResponse(url=_s3_store().download_url(a.storage_path))
    from fastapi.responses import FileResponse

    p = _local_artifact_path(a.storage_path)
    return FileResponse(p, filename=p.name)


@router.get("/artifacts/download/{candidate_id}")
async def download_candidate_artifact(
    candidate_id: str,
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    _get_candidate_or_404(db, candidate_id, user)
    artifact = db.exec(
        select(Artifact).where(
            Artifact.candidate_id == candidate_id,
            Artifact.kind.in_(["model_weights", "onnx_export"]),  # type: ignore[attr-defined]
        ).order_by(Artifact.created_at.desc())  # type: ignore[attr-defined]
    ).first()

    if not artifact:
        raise HTTPException(status_code=404, detail="No downloadable artifact found for this candidate")  # noqa: E501

    if settings.use_s3:
        if not artifact.storage_path.startswith(("jobs/", "uploads/")):
            raise HTTPException(status_code=404, detail="Artifact not found")
        return RedirectResponse(url=_s3_store().download_url(artifact.storage_path))
    from fastapi.responses import FileResponse

    p = _local_artifact_path(artifact.storage_path)
    return FileResponse(
        p, filename=p.name, media_type="application/octet-stream"
    )


@router.get("/jobs/{job_id}/logs")
async def get_job_logs(
    job_id: str,
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
):
    _get_job_or_404(db, job_id, user)
    logs = db.exec(
        select(Log)
        .where(Log.job_id == job_id)
        .order_by(Log.created_at.desc())  # type: ignore[attr-defined]
        .limit(limit)
    ).all()
    return [lg.model_dump() for lg in logs]
