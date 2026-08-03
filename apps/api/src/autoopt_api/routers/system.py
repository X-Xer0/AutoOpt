import os
import tempfile
import threading

from autoopt_ml.benchmark.system_probe import probe_system
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from sqlmodel import Session, func, select

from ..config import settings
from ..deps import get_db
from ..models.model import (
    Artifact,
    CandidateRun,
    Dataset,
    DatasetStatus,
    HardwareProfile,
    JobStatus,
    Metric,
    Model,
    ModelStatus,
    OptimizationJob,
)
from ..services.model_validation import get_model as svc_get_model
from ..services.model_validation import register_model_from_hub

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/system/capabilities")
async def system_capabilities(db: Session = Depends(get_db)):
    caps = probe_system()

    caps["models_registered"] = db.exec(select(func.count(Model.id))).one()
    caps["datasets_registered"] = db.exec(select(func.count(Dataset.id))).one()
    caps["jobs_total"] = db.exec(select(func.count(OptimizationJob.id))).one()
    caps["jobs_running"] = db.exec(
        select(func.count(OptimizationJob.id)).where(
            OptimizationJob.status.in_([
                JobStatus.RUNNING, JobStatus.QUEUED, JobStatus.EVALUATING,
                JobStatus.BASELINE_BENCHMARKING, JobStatus.PLANNING,
            ])
        )
    ).one()

    caps["plugins_available"] = [
        {"id": "baseline", "name": "Baseline", "available": True},
        {"id": "dynamic_int8", "name": "Dynamic INT8 (PyTorch)", "available": True},
        {"id": "onnx_int8", "name": "ONNX INT8", "available": True},
        {"id": "distillation", "name": "Knowledge Distillation", "available": True},
        {"id": "attention_head_pruning", "name": "Attention Head Pruning", "available": True},
        {"id": "combined", "name": "Combined Pipeline", "available": True},
    ]

    return caps



@router.post("/models", status_code=201)
async def register_model(body: dict, db: Session = Depends(get_db)):
    hf_model_id = body.get("hf_model_id")
    if not hf_model_id:
        raise HTTPException(status_code=400, detail="hf_model_id is required")
    revision = body.get("revision", "main")
    try:
        model = register_model_from_hub(db, hf_model_id=hf_model_id, revision=revision)
        return model.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/models")
async def list_models(
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = select(Model)
    if status:
        stmt = stmt.where(Model.status == status)
    stmt = stmt.order_by(Model.created_at.desc()).offset(offset).limit(limit)
    return [m.model_dump() for m in db.exec(stmt).all()]


@router.get("/models/{model_id}")
async def get_model(model_id: str, db: Session = Depends(get_db)):
    model = svc_get_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    return model.model_dump()


@router.get("/models/{model_id}/compatibility")
async def model_compatibility(model_id: str, technique: str | None = Query(None)):
    return {"model_id": model_id, "compatible": True, "techniques": [
        "baseline", "dynamic_int8", "onnx_int8",
        "distillation", "attention_head_pruning", "combined",
    ]}


@router.delete("/models/{model_id}", status_code=204)
async def delete_model(model_id: str, db: Session = Depends(get_db)):
    model = svc_get_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    db.delete(model)
    db.commit()


@router.post("/models/upload", status_code=201)
async def upload_model(
    name: str = "uploaded-model",
    file: UploadFile = File(...),
    config_file: UploadFile | None = File(None),
    tokenizer_file: UploadFile | None = File(None),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.endswith(".safetensors"):
        raise HTTPException(status_code=400, detail="Only .safetensors model files are accepted")

    size = 0
    content = await file.read()
    size = len(content)

    if size > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File exceeds {settings.max_upload_mb}MB limit")  # noqa: E501

    cfg_content = await config_file.read() if config_file else None
    tok_content = await tokenizer_file.read() if tokenizer_file else None

    from autoopt_ml.export.checksums import sha256_bytes
    checksum = sha256_bytes(content)

    model_id = str(__import__("uuid").uuid4())

    if settings.use_s3:
        from autoopt_ml.export.artifact_store import ArtifactStore, S3Backend
        store = ArtifactStore(S3Backend(
            endpoint_url=settings.r2_endpoint_url,
            access_key=settings.r2_access_key,
            secret_key=settings.r2_secret_key,
            bucket=settings.r2_bucket,
        ))
        key = f"uploads/{model_id}/{file.filename}"
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            tmp.write(content)
            tmp.flush()
            store.store(tmp.name, key)
        os.unlink(tmp.name)

        if cfg_content:
            cfg_key = f"uploads/{model_id}/config.json"
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                tmp.write(cfg_content)
                tmp.flush()
                store.store(tmp.name, cfg_key)
            os.unlink(tmp.name)

        if tok_content:
            tok_key = f"uploads/{model_id}/tokenizer.json"
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                tmp.write(tok_content)
                tmp.flush()
                store.store(tmp.name, tok_key)
            os.unlink(tmp.name)
    else:
        upload_dir = os.path.join(settings.artifact_store_path, "uploads", model_id)
        os.makedirs(upload_dir, exist_ok=True)
        with open(os.path.join(upload_dir, file.filename), "wb") as f:
            f.write(content)
        if cfg_content:
            with open(os.path.join(upload_dir, "config.json"), "wb") as f:
                f.write(cfg_content)
        if tok_content:
            with open(os.path.join(upload_dir, "tokenizer.json"), "wb") as f:
                f.write(tok_content)

    from ..models.model import ModelSource
    model = Model(
        id=model_id,
        hf_model_id=name,
        revision="upload",
        task_type="sequence_classification",
        architecture="uploaded",
        label_map={"0": "LABEL_0", "1": "LABEL_1"},
        num_parameters=0,
        source=ModelSource.LOCAL_UPLOAD if hasattr(ModelSource, "LOCAL_UPLOAD") else "local_upload",
        status=ModelStatus.VALID,
        checksum=checksum,
    )

    db.add(model)
    db.commit()
    db.refresh(model)
    return model.model_dump()



@router.post("/datasets", status_code=201)
async def register_dataset(body: dict, db: Session = Depends(get_db)):
    name = body.get("name", body.get("hf_dataset_id", "unnamed"))
    hf_dataset_id = body.get("hf_dataset_id")
    hf_config = body.get("hf_config")
    text_column = body.get("text_column", "sentence")
    label_column = body.get("label_column", "label")
    max_length = body.get("max_sequence_length", 128)
    sampling_limit = body.get("sampling_limit")

    ds = Dataset(
        name=name,
        hf_dataset_id=hf_dataset_id,
        hf_config=hf_config,
        text_column=text_column,
        label_column=label_column,
        max_sequence_length=max_length,
        sampling_limit=sampling_limit,
        status=DatasetStatus.VALID,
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
):
    stmt = select(Dataset).order_by(Dataset.created_at.desc()).offset(offset).limit(limit)
    return [d.model_dump() for d in db.exec(stmt).all()]


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds.model_dump()


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    db.delete(ds)
    db.commit()



@router.get("/hardware-profiles")
async def list_hardware_profiles(db: Session = Depends(get_db)):
    profiles = db.exec(select(HardwareProfile).order_by(HardwareProfile.created_at.desc())).all()
    return [p.model_dump() for p in profiles]


@router.post("/hardware-profiles", status_code=201)
async def create_hardware_profile(body: dict, db: Session = Depends(get_db)):
    hw = HardwareProfile(
        name=body.get("name", "Custom Profile"),
        cpu_model=body.get("cpu_model", "unknown"),
        cpu_cores=body.get("cpu_cores", 1),
        ram_mb=body.get("ram_mb", 1024),
        has_gpu=body.get("has_gpu", False),
        gpu_model=body.get("gpu_model"),
        vram_mb=body.get("vram_mb"),
        is_auto_detected=False,
    )
    db.add(hw)
    db.commit()
    db.refresh(hw)
    return hw.model_dump()



@router.post("/jobs/preview")
async def preview_job(body: dict, db: Session = Depends(get_db)):
    from autoopt_ml.planner.compatibility import generate_preset_candidates
    candidates = generate_preset_candidates(max_candidates=body.get("max_candidates", 10))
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
async def create_job(body: dict, db: Session = Depends(get_db)):
    model_id = body.get("model_id")
    dataset_id = body.get("dataset_id")
    hardware_profile_id = body.get("hardware_profile_id")

    if not all([model_id, dataset_id, hardware_profile_id]):
        raise HTTPException(status_code=400, detail="model_id, dataset_id, and hardware_profile_id are required")  # noqa: E501

    from autoopt_ml.planner.compatibility import generate_preset_candidates

    job = OptimizationJob(
        model_id=model_id,
        dataset_id=dataset_id,
        hardware_profile_id=hardware_profile_id,
        objective=body.get("objective", "balanced"),
        constraints=body.get("constraints", {}),
        experiment_budget=body.get("experiment_budget", {"max_candidates": 10, "max_wallclock_minutes": 10}),  # noqa: E501
        search_mode=body.get("search_mode", "preset"),
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    presets = generate_preset_candidates(
        max_candidates=job.experiment_budget.get("max_candidates", 10)
    )
    for spec in presets:
        candidate = CandidateRun(
            job_id=job.id,
            pipeline_spec={
                "steps": [{"plugin_id": s.plugin_id, "params": s.params} for s in spec.steps],
                "source": spec.source,
            },
            plugin_ids=[s.plugin_id for s in spec.steps],
            is_baseline=(len(spec.steps) == 0),
        )
        db.add(candidate)

    job.status = JobStatus.QUEUED
    db.commit()
    db.refresh(job)

    try:
        from ..queue.rq_client import enqueue_job
        enqueue_job(job.id)
    except Exception:  # noqa: BLE001
        pass

    threading.Thread(
        target=_process_job_background,
        args=(job.id, settings.database_url),
        daemon=True,
    ).start()

    return job.model_dump()


def _process_job_background(job_id: str, database_url: str):
    try:
        from autoopt_worker.orchestrator import execute_job_wrapper
        execute_job_wrapper(job_id, database_url)
    except Exception:  # noqa: BLE001
        pass


@router.get("/jobs")
async def list_jobs(
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = select(OptimizationJob).order_by(OptimizationJob.created_at.desc())
    if status:
        stmt = stmt.where(OptimizationJob.status == status)
    stmt = stmt.offset(offset).limit(limit)
    jobs = db.exec(stmt).all()
    result = []
    for j in jobs:
        d = j.model_dump()
        candidate_count = db.exec(
            select(func.count(CandidateRun.id)).where(CandidateRun.job_id == j.id)
        ).one()
        d["candidate_count"] = candidate_count
        result.append(d)
    return result


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(OptimizationJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    d = job.model_dump()
    d["candidates"] = [
        c.model_dump() for c in db.exec(
            select(CandidateRun).where(CandidateRun.job_id == job_id)
        ).all()
    ]
    return d


@router.post("/jobs/{job_id}/cancel", status_code=202)
async def cancel_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(OptimizationJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.cancel_requested = True
    job.status = JobStatus.CANCELLING
    db.commit()
    return {"status": "cancelling", "job_id": job_id}


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(OptimizationJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status in [JobStatus.RUNNING, JobStatus.QUEUED]:
        raise HTTPException(status_code=409, detail="Cannot delete an active job. Cancel it first.")
    db.delete(job)
    db.commit()


@router.get("/jobs/{job_id}/recommendation")
async def get_recommendation(job_id: str, db: Session = Depends(get_db)):
    job = db.get(OptimizationJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in [JobStatus.COMPLETED, JobStatus.PARTIALLY_COMPLETED]:
        raise HTTPException(status_code=409, detail="Job not yet completed")
    return {
        "recommended_candidate_id": job.recommended_candidate_id,
        "explanation": job.recommendation_explanation or "No recommendation available yet.",
    }


@router.get("/jobs/{job_id}/metrics")
async def get_job_metrics(job_id: str, db: Session = Depends(get_db)):
    candidates = db.exec(
        select(CandidateRun).where(CandidateRun.job_id == job_id)
    ).all()
    result = []
    for c in candidates:
        metric = db.exec(
            select(Metric).where(Metric.candidate_id == c.id)
        ).first()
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
async def get_pareto(job_id: str, db: Session = Depends(get_db)):
    from autoopt_ml.planner.pareto import MetricVector, compute_pareto_frontier
    candidates = db.exec(
        select(CandidateRun).where(
            CandidateRun.job_id == job_id,
            CandidateRun.status == CandidateRun.status.__class__.COMPLETED,
        )
    ).all()
    vectors = []
    for c in candidates:
        m = db.exec(select(Metric).where(Metric.candidate_id == c.id)).first()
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
async def get_job_candidates(job_id: str, db: Session = Depends(get_db)):
    candidates = db.exec(
        select(CandidateRun).where(CandidateRun.job_id == job_id)
    ).all()
    return [c.model_dump() for c in candidates]


@router.get("/candidates/{candidate_id}")
async def get_candidate(candidate_id: str, db: Session = Depends(get_db)):
    c = db.get(CandidateRun, candidate_id)
    if not c:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return c.model_dump()


@router.post("/candidates/{candidate_id}/retry", status_code=201)
async def retry_candidate(candidate_id: str, db: Session = Depends(get_db)):
    original = db.get(CandidateRun, candidate_id)
    if not original:
        raise HTTPException(status_code=404, detail="Candidate not found")
    new_c = CandidateRun(
        job_id=original.job_id,
        pipeline_spec=original.pipeline_spec,
        plugin_ids=original.plugin_ids,
        is_baseline=original.is_baseline,
        status=CandidateRun.status.__class__.QUEUED,
    )
    db.add(new_c)
    db.commit()
    db.refresh(new_c)
    return new_c.model_dump()


@router.get("/candidates/{candidate_id}/manifest")
async def get_manifest(candidate_id: str, db: Session = Depends(get_db)):
    c = db.get(CandidateRun, candidate_id)
    if not c:
        raise HTTPException(status_code=404, detail="Candidate not found")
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


@router.get("/artifacts/{artifact_id}")
async def get_artifact(artifact_id: str, db: Session = Depends(get_db)):
    a = db.get(Artifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Artifact not found")
    return a.model_dump()


@router.get("/artifacts/{artifact_id}/download")
async def download_artifact(artifact_id: str, db: Session = Depends(get_db)):
    a = db.get(Artifact, artifact_id)
    if not a:
        raise HTTPException(status_code=404, detail="Artifact not found")

    if settings.use_s3:
        from autoopt_ml.export.artifact_store import ArtifactStore, S3Backend
        store = ArtifactStore(S3Backend(
            endpoint_url=settings.r2_endpoint_url,
            access_key=settings.r2_access_key,
            secret_key=settings.r2_secret_key,
            bucket=settings.r2_bucket,
        ))
        url = store.download_url(a.storage_path)
        return RedirectResponse(url=url)
    else:
        from fastapi.responses import FileResponse
        if not os.path.exists(a.storage_path):
            raise HTTPException(status_code=404, detail="Artifact file not found on disk")
        return FileResponse(a.storage_path, filename=os.path.basename(a.storage_path))


@router.get("/artifacts/download/{candidate_id}")
async def download_candidate_artifact(candidate_id: str, db: Session = Depends(get_db)):
    artifact = db.exec(
        select(Artifact).where(
            Artifact.candidate_id == candidate_id,
            Artifact.kind.in_(["model_weights", "onnx_export"]),
        ).order_by(Artifact.created_at.desc())
    ).first()

    if not artifact:
        raise HTTPException(status_code=404, detail="No downloadable artifact found for this candidate")  # noqa: E501

    if settings.use_s3:
        from autoopt_ml.export.artifact_store import ArtifactStore, S3Backend
        store = ArtifactStore(S3Backend(
            endpoint_url=settings.r2_endpoint_url,
            access_key=settings.r2_access_key,
            secret_key=settings.r2_secret_key,
            bucket=settings.r2_bucket,
        ))
        url = store.download_url(artifact.storage_path)
        return RedirectResponse(url=url)
    else:
        from fastapi.responses import FileResponse
        if not os.path.exists(artifact.storage_path):
            raise HTTPException(status_code=404, detail="Artifact file not found on disk")
        return FileResponse(
            artifact.storage_path,
            filename=os.path.basename(artifact.storage_path),
            media_type="application/octet-stream",
        )


@router.get("/jobs/{job_id}/logs")
async def get_job_logs(job_id: str, db: Session = Depends(get_db)):
    return []
