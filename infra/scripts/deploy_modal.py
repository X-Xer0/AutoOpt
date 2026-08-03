"""Modal deployment script for AutoOpt ML Worker.

Deploy with: modal deploy infra/scripts/deploy_modal.py

The worker listens for Redis jobs, executes ML optimization tasks
(benchmarking, quantization, distillation, pruning), and stores
results back to the database.

Requires:
  - MODAL_TOKEN (set via `modal token set`)
  - DATABASE_URL (Postgres preferred for cloud)
  - REDIS_URL (e.g. Upstash)
  - R2_ENDPOINT_URL, R2_ACCESS_KEY, R2_SECRET_KEY, R2_BUCKET (for artifacts)
  - HF_HOME (Hugging Face cache, mounted as volume)
"""

import os
import sys
import time
import tempfile
from datetime import datetime, timezone

import modal

app = modal.App("autoopt-worker")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0",
        "transformers>=4.40",
        "datasets>=4.0",
        "evaluate>=0.4",
        "safetensors>=0.8",
        "optimum>=2.0",
        "onnxruntime>=1.20",
        "optuna>=4.0",
        "psutil>=5.0",
        "redis>=5.0",
        "rq>=2.0",
        "sqlmodel>=0.0.30",
        "fastapi>=0.100",
    )
    .env(
        {
            "HF_HOME": "/hf_cache",
            "TRANSFORMERS_CACHE": "/hf_cache",
        }
    )
)


@app.function(
    image=image,
    volumes={"/hf_cache": hf_cache},
    timeout=60 * 60,  # 1 hour max per job
    cpu=4,
    memory=4096,
)
def execute_job(job_id: str, database_url: str):
    """Execute a full optimization job. Called by RQ worker or directly."""
    import sqlmodel
    from autoopt_api.models.model import (
        OptimizationJob, CandidateRun, Metric, Artifact,
        JobStatus, CandidateStatus, ArtifactKind, ExportFormat,
    )
    from autoopt_ml.benchmark.harness import run_benchmark
    from autoopt_ml.plugins.baseline import BaselinePlugin
    from autoopt_ml.plugins.quant_dynamic_int8 import DynamicInt8Plugin
    from autoopt_ml.plugins.quant_onnx_int8 import OnnxInt8Plugin
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.export.checksums import sha256_file, get_file_size
    from autoopt_ml.export.artifact_store import ArtifactStore, LocalFSBackend

    PLUGIN_REGISTRY = {
        "baseline": BaselinePlugin(),
        "dynamic_int8": DynamicInt8Plugin(),
        "onnx_int8": OnnxInt8Plugin(),
    }

    engine = sqlmodel.create_engine(database_url)
    artifact_store = ArtifactStore(LocalFSBackend("/tmp/artifacts"))
    os.makedirs("/tmp/artifacts", exist_ok=True)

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

        results = []
        for candidate in candidates:
            if job.cancel_requested:
                candidate.status = CandidateStatus.CANCELLED
                session.commit()
                continue

            candidate.status = CandidateStatus.RUNNING
            candidate.started_at = datetime.now(timezone.utc)
            session.commit()

            try:
                from autoopt_ml.loading.model_factory import create_tiny_bert
                model, tokenizer = create_tiny_bert()

                spec = candidate.pipeline_spec
                steps = spec.get("steps", []) if isinstance(spec, dict) else getattr(spec, "steps", [])

                current_model = model
                for step in steps:
                    plugin_id = step.get("plugin_id", "baseline") if isinstance(step, dict) else getattr(step, "plugin_id", "baseline")
                    plugin = PLUGIN_REGISTRY.get(plugin_id, PLUGIN_REGISTRY["baseline"])
                    config = PluginConfig(max_sequence_length=32)
                    prepared = plugin.prepare(current_model, tokenizer, config)
                    current_model = plugin.execute(prepared)

                eval_texts = ["Test sentence for benchmarking.", "Another test sentence."]
                benchmark = run_benchmark(
                    model=current_model,
                    tokenizer=tokenizer,
                    eval_texts=eval_texts,
                    batch_sizes=[1],
                    max_sequence_length=32,
                    warmup_repetitions=3,
                    timed_repetitions=10,
                )

                metric = Metric(
                    candidate_id=candidate.id,
                    task_metric_name="accuracy",
                    task_metric_value=0.0,
                    model_size_bytes=0,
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
                candidate.completed_at = datetime.now(timezone.utc)
                session.commit()

                results.append({"candidate_id": candidate.id, "status": "completed"})

            except Exception as e:
                candidate.status = CandidateStatus.FAILED
                candidate.failure_reason = str(e)
                session.commit()
                results.append({"candidate_id": candidate.id, "status": "failed", "reason": str(e)})

        all_completed = all(
            r["status"] == "completed" for r in results
        )
        job.status = JobStatus.COMPLETED if all_completed else JobStatus.PARTIALLY_COMPLETED
        job.completed_at = datetime.now(timezone.utc)
        session.commit()

        job_d = job.model_dump()
        job_d["candidate_count"] = len(candidates)
        return {"status": "completed", "job": job_d, "results": results}


@app.function(
    image=image,
    volumes={"/hf_cache": hf_cache},
    timeout=24 * 60 * 60,
    cpu=1,
    memory=1024,
)
def run_worker_loop(database_url: str, redis_url: str):
    """Long-running worker that polls Redis for jobs."""
    import redis
    from rq import Worker, Queue, Connection

    conn = redis.from_url(redis_url)
    with Connection(conn):
        queues = [Queue("default", connection=conn)]
        worker = Worker(queues)
        print(f"Worker started, listening on 'default' queue...")
        worker.work()
