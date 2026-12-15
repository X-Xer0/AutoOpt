"""Worker orchestrator - job execution engine called by RQ.

Loads the job's *registered* model and dataset (unless demo mode is
explicitly enabled), runs each candidate's plugin pipeline with its
step params, benchmarks, measures real accuracy on the eval split when
labels are available, persists artifacts with correct sizes/checksums,
and finalizes Pareto + recommendation. Failures fail the candidate --
they are never swallowed into a COMPLETED status.
"""

import copy
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class JobInputs:
    model: Any
    tokenizer: Any
    eval_texts: list[str]
    eval_labels: list[int] | None
    train_texts: list[str] | None
    train_labels: list[int] | None
    max_sequence_length: int
    is_demo: bool


def _demo_mode() -> bool:
    return os.environ.get("AUTOOPT_DEMO_TINY_BERT", "").lower() in {"1", "true", "yes"}


def execute_job_wrapper(job_id: str, database_url: str | None = None):
    """Worker entrypoint (RQ target). Reads DATABASE_URL from the worker's
    own environment when not explicitly given by the (trusted, in-process)
    API thread fallback."""
    db_url = database_url or os.environ.get("DATABASE_URL", "sqlite:///./autoopt_dev.db")

    import sqlmodel
    from autoopt_api.models.model import (
        CandidateRun,
        CandidateStatus,
        JobStatus,
        OptimizationJob,
    )

    engine = sqlmodel.create_engine(db_url)
    _ensure_plugins()
    try:
        with sqlmodel.Session(engine) as session:
            job = session.get(OptimizationJob, job_id)
            if not job:
                log.error("Job %s not found", job_id)
                return {"status": "error", "reason": "Job not found"}

            if job.status == JobStatus.QUEUED:
                job.status = JobStatus.RUNNING
            job.started_at = job.started_at or datetime.now(UTC)
            session.commit()

            candidates = session.exec(
                sqlmodel.select(CandidateRun).where(CandidateRun.job_id == job_id)
            ).all()

            if job.cancel_requested or job.status == JobStatus.CANCELLING:
                for candidate in candidates:
                    if candidate.status == CandidateStatus.QUEUED:
                        candidate.status = CandidateStatus.CANCELLED
                session.commit()
                _finalize_job(job, session)
                return {"status": "cancelled"}

            # Only QUEUED candidates run: re-executing a job never duplicates
            # Metric/Artifact rows for already-finished candidates.
            queued = [c for c in candidates if c.status == CandidateStatus.QUEUED]
            if queued:
                try:
                    inputs = _load_job_inputs(session, job)
                except Exception as exc:  # noqa: BLE001
                    for candidate in queued:
                        candidate.status = CandidateStatus.FAILED
                        candidate.failure_reason = f"input loading failed: {exc}"[:500]
                    session.commit()
                else:
                    for candidate in queued:
                        session.refresh(job)
                        if job.cancel_requested:
                            candidate.status = CandidateStatus.CANCELLED
                            session.commit()
                            continue
                        run_single_candidate(candidate, session, inputs)

            _finalize_job(job, session)
            return {"status": "ok"}
    finally:
        engine.dispose()


_PLUGINS = None


def _ensure_plugins():
    global _PLUGINS
    if _PLUGINS:
        return _PLUGINS
    from autoopt_ml.plugins.baseline import BaselinePlugin
    from autoopt_ml.plugins.combined import CombinedPipelinePlugin
    from autoopt_ml.plugins.distillation import DistillationPlugin
    from autoopt_ml.plugins.prune_attention_heads import AttentionHeadPruningPlugin
    from autoopt_ml.plugins.quant_dynamic_int8 import DynamicInt8Plugin
    from autoopt_ml.plugins.quant_onnx_int8 import OnnxInt8Plugin

    _PLUGINS = {
        "baseline": BaselinePlugin(),
        "dynamic_int8": DynamicInt8Plugin(),
        "onnx_int8": OnnxInt8Plugin(),
        "distillation": DistillationPlugin(),
        "attention_head_pruning": AttentionHeadPruningPlugin(),
        "combined": CombinedPipelinePlugin([OnnxInt8Plugin()]),
    }
    return _PLUGINS


def _load_job_inputs(session, job) -> JobInputs:
    from autoopt_api.models.model import Dataset, Model

    if _demo_mode():
        from autoopt_ml.loading.model_factory import create_tiny_bert

        model, tokenizer = create_tiny_bert()
        return JobInputs(
            model=model,
            tokenizer=tokenizer,
            eval_texts=["Test sentence for benchmarking.", "Another test for metrics."],
            eval_labels=None,
            train_texts=None,
            train_labels=None,
            max_sequence_length=32,
            is_demo=True,
        )

    model_row = session.get(Model, job.model_id)
    if model_row is None:
        raise RuntimeError(f"job references missing model {job.model_id}")
    # Uploaded models are stored without a loadable reference (no HF id /
    # path column); fail honestly instead of benchmarking something else.
    if str(model_row.source) != "hf_hub" and model_row.revision == "upload":
        raise RuntimeError(
            "uploaded-model execution is not supported yet: the upload is "
            "stored but not wired into the loading path"
        )

    from autoopt_ml.loading.model_loader import load_model_metadata

    metadata = load_model_metadata(
        model_row.hf_model_id, revision=model_row.revision, load_weights=True
    )
    if metadata.model is None or metadata.tokenizer is None:
        raise RuntimeError(f"could not load model {model_row.hf_model_id!r}")

    dataset_row = session.get(Dataset, job.dataset_id)
    if dataset_row is None:
        raise RuntimeError(f"job references missing dataset {job.dataset_id}")
    if not dataset_row.hf_dataset_id:
        raise RuntimeError("dataset has no hf_dataset_id; cannot load evaluation data")

    from autoopt_ml.loading.dataset_loader import load_classification_dataset

    loaded = load_classification_dataset(
        dataset_row.hf_dataset_id,
        config=dataset_row.hf_config,
        text_column=dataset_row.text_column or "sentence",
        label_column=dataset_row.label_column or "label",
        max_sequence_length=dataset_row.max_sequence_length or 128,
        sampling_limit=dataset_row.sampling_limit,
    )
    text_col = loaded["text_column"]
    label_col = loaded["label_column"]

    def _rows(split_name: str | None, cap: int) -> tuple[list[str], list[int]]:
        if not split_name or split_name not in loaded["splits"]:
            return [], []
        data = loaded["splits"][split_name]["data"]
        rows = list(data.select(range(min(cap, len(data)))) ) if hasattr(data, "select") else list(data)[:cap]
        texts = [str(r[text_col]) for r in rows]
        labels = [int(r[label_col]) for r in rows]
        return texts, labels

    eval_split = loaded["eval_split_name"]
    eval_texts, eval_labels = _rows(eval_split, 256)
    if not eval_texts:
        raise RuntimeError(
            f"dataset {dataset_row.hf_dataset_id!r} has no usable eval split "
            f"({eval_split!r}); quality cannot be measured"
        )
    train_texts, train_labels = _rows("train", 512)
    return JobInputs(
        model=metadata.model,
        tokenizer=metadata.tokenizer,
        eval_texts=eval_texts,
        eval_labels=eval_labels,
        train_texts=train_texts or None,
        train_labels=train_labels or None,
        max_sequence_length=dataset_row.max_sequence_length or 128,
        is_demo=False,
    )


def _config_from_step(step: dict, inputs: JobInputs):
    from autoopt_ml.plugins.base import PluginConfig

    params = step.get("params") or {}
    allowed = {
        "temperature", "alpha", "pruning_ratio", "student_hf_id",
        "num_epochs", "learning_rate", "batch_size", "max_train_samples",
    }
    kwargs = {k: v for k, v in params.items() if k in allowed}
    return PluginConfig(
        max_sequence_length=inputs.max_sequence_length,
        train_texts=inputs.train_texts,
        train_labels=inputs.train_labels,
        **kwargs,
    )


def _persist_artifacts(exported_files: list[str], job_id: str, candidate_id: str) -> list[str]:
    """Copy exported files to persistent storage. Sizes/checksums must be
    taken from the *source* files (S3 keys are not local paths)."""
    artifact_store_path = os.environ.get("ARTIFACT_STORE_PATH", "./artifacts")
    s3_endpoint = os.environ.get("R2_ENDPOINT_URL", "")
    s3_key = os.environ.get("R2_ACCESS_KEY", "")
    s3_secret = os.environ.get("R2_SECRET_KEY", "")
    s3_bucket = os.environ.get("R2_BUCKET", "autoopt-models")
    use_s3 = bool(s3_endpoint and s3_key and s3_secret and s3_bucket)

    persistent: list[str] = []
    for fpath in exported_files:
        if not os.path.exists(fpath):
            continue
        rel = Path(fpath)
        # Preserve step subdir to avoid basename collisions across steps.
        key_parts = ["jobs", job_id, candidate_id]
        parent = rel.parent.name
        if parent and parent != candidate_id:
            key_parts.append(parent)
        key_parts.append(rel.name)
        key = "/".join(key_parts)

        if use_s3:
            import boto3

            client = boto3.client(
                "s3",
                endpoint_url=s3_endpoint,
                aws_access_key_id=s3_key,
                aws_secret_access_key=s3_secret,
            )
            client.upload_file(fpath, s3_bucket, key)
            persistent.append(key)
        else:
            dest = Path(artifact_store_path) / Path(key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fpath, dest)
            persistent.append(str(dest))
    return persistent


def _log(session, job_id: str, candidate_id: str | None, severity: str, message: str) -> None:
    try:
        from autoopt_api.models.model import Log, Severity

        session.add(
            Log(
                job_id=job_id,
                candidate_id=candidate_id,
                severity=getattr(Severity, severity.upper(), Severity.INFO),
                message=message[:1000],
            )
        )
    except Exception:
        log.debug("log row write failed", exc_info=True)


def run_single_candidate(candidate, session, inputs: JobInputs):
    from autoopt_api.models.model import (
        Artifact,
        ArtifactKind,
        CandidateStatus,
        Metric,
    )
    from autoopt_ml.benchmark.harness import run_benchmark
    from autoopt_ml.export.checksums import get_file_size, sha256_file
    from autoopt_ml.plugins.base import PluginConfig

    started = time.perf_counter()
    candidate.status = CandidateStatus.RUNNING
    candidate.started_at = datetime.now(UTC)
    session.commit()
    _log(session, candidate.job_id, candidate.id, "INFO", f"Candidate {candidate.id} started")
    session.commit()

    try:
        spec = candidate.pipeline_spec
        steps = spec.get("steps", []) if isinstance(spec, dict) else []
        plugins = _ensure_plugins()

        current_model = copy.deepcopy(inputs.model)
        tokenizer = inputs.tokenizer
        exported_files: list[str] = []

        with tempfile.TemporaryDirectory() as export_dir:
            if not steps:
                baseline = plugins["baseline"]
                prepared = baseline.prepare(
                    current_model, tokenizer,
                    PluginConfig(max_sequence_length=inputs.max_sequence_length),
                )
                current_model = baseline.execute(prepared)
                exported_files.extend(
                    baseline.export(current_model, os.path.join(export_dir, "baseline"))
                )
            for step in steps:
                plugin_id = step.get("plugin_id") if isinstance(step, dict) else None
                plugin = plugins.get(plugin_id) if plugin_id else None
                if plugin is None:
                    raise RuntimeError(f"Unknown plugin_id {plugin_id!r}")
                config = _config_from_step(step, inputs)
                prepared = plugin.prepare(current_model, tokenizer, config)
                current_model = plugin.execute(prepared)
                step_dir = Path(export_dir) / str(plugin_id)
                step_dir.mkdir(parents=True, exist_ok=True)
                exported_files.extend(plugin.export(current_model, str(step_dir)))

            if not exported_files:
                raise RuntimeError("pipeline produced no artifacts")

            benchmark = run_benchmark(
                model=current_model,
                tokenizer=tokenizer,
                eval_texts=inputs.eval_texts,
                batch_sizes=[1],
                max_sequence_length=inputs.max_sequence_length,
                warmup_repetitions=3,
                timed_repetitions=10,
            )

            accuracy: float | None = None
            if inputs.eval_labels is not None:
                from autoopt_ml.evaluation.metrics import evaluate_model

                accuracy = evaluate_model(
                    current_model, tokenizer, inputs.eval_texts, inputs.eval_labels
                )

            # Sizes/checksums from source files before persistence.
            file_stats = {
                f: (get_file_size(f), sha256_file(f)) for f in exported_files
            }
            artifact_size_bytes = sum(sz for sz, _ in file_stats.values())
            persistent_paths = _persist_artifacts(
                exported_files, candidate.job_id, candidate.id
            )
            if len(persistent_paths) != len(exported_files):
                raise RuntimeError("artifact persistence failed for some files")
            for src, stored_path in zip(exported_files, persistent_paths, strict=True):
                size, checksum = file_stats[src]
                kind = (
                    ArtifactKind.ONNX_EXPORT
                    if src.endswith(".onnx")
                    else ArtifactKind.MODEL_WEIGHTS
                )
                session.add(
                    Artifact(
                        candidate_id=candidate.id,
                        kind=kind,
                        storage_path=stored_path,
                        size_bytes=size,
                        checksum_sha256=checksum,
                    )
                )

            for _attr in ("_autoopt_onnx_quantized_path", "_autoopt_onnx_raw_path"):
                _p = getattr(current_model, _attr, None)
                if _p:
                    try:
                        os.unlink(_p)
                    except OSError:
                        pass

            metric = Metric(
                candidate_id=candidate.id,
                task_metric_name="accuracy" if accuracy is not None else "demo_unmeasured",
                task_metric_value=accuracy if accuracy is not None else 0.0,
                model_size_bytes=artifact_size_bytes,
                total_params=benchmark.total_params,
                nonzero_params=benchmark.nonzero_params,
                sparsity_pct=benchmark.sparsity_pct,
                cold_start_latency_ms=benchmark.cold_start_latency_ms,
                p50_latency_ms=benchmark.p50_latency_ms,
                p95_latency_ms=benchmark.p95_latency_ms,
                throughput_samples_per_sec=benchmark.throughput_samples_per_sec,
                peak_ram_mb=benchmark.peak_ram_mb,
                peak_vram_mb=benchmark.peak_vram_mb,
                optimization_duration_sec=time.perf_counter() - started,
            )
            session.add(metric)

        candidate.status = CandidateStatus.COMPLETED
        candidate.failure_reason = None
        candidate.completed_at = datetime.now(UTC)
        _log(session, candidate.job_id, candidate.id, "INFO", f"Candidate {candidate.id} completed")
        session.commit()

    except Exception as e:  # noqa: BLE001
        candidate.status = CandidateStatus.FAILED
        candidate.failure_reason = str(e)[:500]
        candidate.completed_at = datetime.now(UTC)
        _log(session, candidate.job_id, candidate.id, "ERROR", f"Candidate failed: {e}"[:1000])
        session.commit()


def _finalize_job(job, session):
    from autoopt_api.models.model import (
        CandidateRun,
        CandidateStatus,
        JobStatus,
        Metric,
    )
    from sqlmodel import select

    candidates = session.exec(
        select(CandidateRun).where(CandidateRun.job_id == job.id)
    ).all()
    if not candidates:
        job.status = JobStatus.FAILED
        job.completed_at = datetime.now(UTC)
        session.commit()
        return

    terminal = {
        CandidateStatus.COMPLETED, CandidateStatus.FAILED,
        CandidateStatus.CANCELLED, CandidateStatus.FAILED_CONSTRAINT,
    }
    statuses = [c.status for c in candidates]
    if not all(s in terminal for s in statuses):
        return  # still queued/running (e.g. retry enqueued later)

    completed = [c for c in candidates if c.status == CandidateStatus.COMPLETED]
    if job.cancel_requested and not completed:
        job.status = JobStatus.CANCELLED
    elif len(completed) == len(candidates):
        job.status = JobStatus.COMPLETED
    elif completed:
        job.status = JobStatus.PARTIALLY_COMPLETED
    else:
        job.status = JobStatus.FAILED
    job.completed_at = datetime.now(UTC)

    if completed:
        try:
            from autoopt_ml.planner.pareto import MetricVector, compute_pareto_frontier
            from autoopt_ml.planner.recommend import (
                generate_recommendation,
                rank_candidates,
            )

            vectors: list[MetricVector] = []
            baseline_vector = None
            label_map = {}
            for c in candidates:
                label_map[c.id] = " → ".join(c.plugin_ids) if c.plugin_ids else "Baseline"
                if c.status != CandidateStatus.COMPLETED:
                    continue
                m = session.exec(select(Metric).where(Metric.candidate_id == c.id)).first()
                if m:
                    vec = MetricVector(
                        candidate_id=c.id,
                        quality=m.task_metric_value or 0,
                        size_mb=m.model_size_bytes / (1024 * 1024),
                        p95_latency_ms=m.p95_latency_ms,
                        peak_ram_mb=m.peak_ram_mb,
                        throughput=m.throughput_samples_per_sec,
                    )
                    vectors.append(vec)
                    if c.is_baseline:
                        baseline_vector = vec
            if vectors:
                pareto_ids = compute_pareto_frontier(vectors)
                obj = job.objective.value if hasattr(job.objective, "value") else str(job.objective)
                recommended_id = rank_candidates(
                    pareto_ids, vectors, obj,
                    constraints=job.constraints or {},
                    baseline=baseline_vector,
                )
                if recommended_id:
                    recommended_vec = next(
                        (v for v in vectors if v.candidate_id == recommended_id), None
                    )
                    if recommended_vec and baseline_vector:
                        job.recommended_candidate_id = recommended_id
                        job.recommendation_explanation = generate_recommendation(
                            recommended_id,
                            label_map.get(recommended_id, recommended_id[:8]),
                            baseline_vector,
                            recommended_vec,
                            obj,
                            job.constraints or {},
                        )
        except Exception as e:  # noqa: BLE001
            log.warning("Recommendation failed for job %s: %s", job.id, e)
            _log(session, job.id, None, "WARNING", f"Recommendation failed: {e}")

    session.commit()
