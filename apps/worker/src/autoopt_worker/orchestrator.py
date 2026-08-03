"""Worker orchestrator - job execution engine called by RQ/Modal"""

import os
import shutil
import tempfile
from datetime import datetime, timezone


def execute_job_wrapper(job_id: str, database_url: str | None = None):
    """Wrapper function for RQ. Called by the queue."""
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

    with sqlmodel.Session(engine) as session:
        job = session.get(OptimizationJob, job_id)
        if not job:
            return {"status": "error", "reason": "Job not found"}

        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        session.commit()

        candidates = session.exec(
            sqlmodel.select(CandidateRun).where(CandidateRun.job_id == job_id)
        ).all()

        for candidate in candidates:
            if job.cancel_requested:
                candidate.status = CandidateStatus.CANCELLED
                session.commit()
                continue

            run_single_candidate(candidate, session)

        _finalize_job(job, session)


_PLUGINS = None


def _ensure_plugins():
    global _PLUGINS
    if _PLUGINS:
        return _PLUGINS
    from autoopt_ml.plugins.baseline import BaselinePlugin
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
    }
    return _PLUGINS


def _persist_artifacts(exported_files: list[str], job_id: str, candidate_id: str) -> list[str]:
    """Copy exported files to persistent location. Returns persistent paths."""
    persistent = []
    artifact_store_path = os.environ.get("ARTIFACT_STORE_PATH", "./artifacts")
    s3_endpoint = os.environ.get("R2_ENDPOINT_URL", "")
    s3_key = os.environ.get("R2_ACCESS_KEY", "")
    s3_secret = os.environ.get("R2_SECRET_KEY", "")
    s3_bucket = os.environ.get("R2_BUCKET", "autoopt-models")

    use_s3 = bool(s3_endpoint and s3_key and s3_bucket)

    for fpath in exported_files:
        if not os.path.exists(fpath):
            continue
        base = os.path.basename(fpath)
        key = f"jobs/{job_id}/{candidate_id}/{base}"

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
            dest_dir = os.path.join(artifact_store_path, "jobs", job_id, candidate_id)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, base)
            shutil.copy2(fpath, dest)
            persistent.append(dest)

    return persistent


def run_single_candidate(candidate, session):
    from autoopt_api.models.model import Artifact, ArtifactKind, CandidateStatus, Metric
    from autoopt_ml.benchmark.harness import run_benchmark
    from autoopt_ml.export.checksums import get_file_size, sha256_file
    from autoopt_ml.plugins.base import PluginConfig

    candidate.status = CandidateStatus.RUNNING
    candidate.started_at = datetime.now(timezone.utc)
    session.commit()

    try:
        from autoopt_ml.loading.model_factory import create_tiny_bert
        model, tokenizer = create_tiny_bert()

        spec = candidate.pipeline_spec
        steps = spec.get("steps", []) if isinstance(spec, dict) else []
        plugins = _ensure_plugins()

        current_model = model
        artifact_size_bytes = 0
        exported_files: list[str] = []

        with tempfile.TemporaryDirectory() as export_dir:
            if not steps:
                baseline = plugins.get("baseline")
                if baseline:
                    step_dir = os.path.join(export_dir, "baseline")
                    os.makedirs(step_dir, exist_ok=True)
                    try:
                        prepared = baseline.prepare(current_model, tokenizer, PluginConfig(max_sequence_length=32))
                        current_model = baseline.execute(prepared)
                        step_files = baseline.export(current_model, step_dir)
                        exported_files.extend(step_files)
                    except Exception:  # noqa: BLE001, S110
                        pass

            for step in steps:
                plugin_id = step.get("plugin_id", "baseline") if isinstance(step, dict) else "baseline"
                plugin = plugins.get(plugin_id, plugins["baseline"])
                config = PluginConfig(max_sequence_length=32)

                prepared = plugin.prepare(current_model, tokenizer, config)
                current_model = plugin.execute(prepared)

                step_dir = os.path.join(export_dir, plugin_id)
                os.makedirs(step_dir, exist_ok=True)
                try:
                    step_files = plugin.export(current_model, step_dir)
                    exported_files.extend(step_files)
                except Exception:  # noqa: BLE001, S110
                    pass

            eval_texts = ["Test sentence for benchmarking.", "Another test for metrics."]
            benchmark = run_benchmark(
                model=current_model,
                tokenizer=tokenizer,
                eval_texts=eval_texts,
                batch_sizes=[1],
                max_sequence_length=32,
                warmup_repetitions=3,
                timed_repetitions=10,
            )

            persistent_paths = _persist_artifacts(exported_files, candidate.job_id, candidate.id)
            if persistent_paths:
                artifact_size_bytes = sum(get_file_size(f) for f in persistent_paths)
                artifact_size_bytes += sum(
                    get_file_size(f) for f in exported_files if f not in persistent_paths
                )
                for stored_path in persistent_paths:
                    size = get_file_size(stored_path)
                    artifact = Artifact(
                        candidate_id=candidate.id,
                        kind=ArtifactKind.MODEL_WEIGHTS,
                        storage_path=stored_path,
                        size_bytes=size,
                        checksum_sha256=sha256_file(stored_path),
                    )
                    session.add(artifact)

            metric = Metric(
                candidate_id=candidate.id,
                task_metric_name="accuracy",
                task_metric_value=0.0,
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
                optimization_duration_sec=0.0,
            )
            session.add(metric)

            candidate.status = CandidateStatus.COMPLETED
            candidate.failure_reason = None
            candidate.completed_at = datetime.now(timezone.utc)
            session.commit()

    except Exception as e:  # noqa: BLE001
        candidate.status = CandidateStatus.FAILED
        candidate.failure_reason = str(e)[:500]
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

    statuses = [c.status for c in candidates]
    all_done = all(
        s in [CandidateStatus.COMPLETED, CandidateStatus.FAILED, CandidateStatus.CANCELLED, CandidateStatus.FAILED_CONSTRAINT]
        for s in statuses
    )

    completed_count = sum(1 for s in statuses if s == CandidateStatus.COMPLETED)

    if all_done:
        if completed_count == len(candidates):
            job.status = JobStatus.COMPLETED
        elif completed_count > 0:
            job.status = JobStatus.PARTIALLY_COMPLETED
        else:
            job.status = JobStatus.FAILED

        job.completed_at = datetime.now(timezone.utc)

        if completed_count > 0:
            try:
                from autoopt_ml.planner.pareto import (
                    MetricVector,
                    compute_pareto_frontier,
                )
                from autoopt_ml.planner.recommend import (
                    generate_recommendation,
                    rank_candidates,
                )

                vectors = []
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
                    recommended_id = rank_candidates(pareto_ids, vectors, obj)
                    if recommended_id:
                        recommended_vec = next((v for v in vectors if v.candidate_id == recommended_id), None)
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
            except Exception:  # noqa: BLE001, S110
                pass

        session.commit()
