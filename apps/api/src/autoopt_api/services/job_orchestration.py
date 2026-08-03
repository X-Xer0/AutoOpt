from sqlmodel import Session

from ..models.model import (
    CandidateRun,
    ExportFormat,
    Metric,
    OptimizationJob,
)


def create_job(
    session: Session,
    model_id: str,
    dataset_id: str,
    hardware_profile_id: str,
    objective: str = "balanced",
    constraints: dict | None = None,
    search_mode: str = "preset",
    experiment_budget: dict | None = None,
) -> OptimizationJob:
    job = OptimizationJob(
        model_id=model_id,
        dataset_id=dataset_id,
        hardware_profile_id=hardware_profile_id,
        objective=objective,
        constraints=constraints or {},
        technique_selection={"mode": "auto"},
        experiment_budget=experiment_budget or {"max_candidates": 20, "max_wallclock_minutes": 30},
        search_mode=search_mode,
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def create_candidates(
    session: Session,
    job: OptimizationJob,
    pipeline_specs: list[dict],
) -> list[CandidateRun]:
    candidates = []
    for i, spec in enumerate(pipeline_specs):
        plugin_ids = [s.get("plugin_id", "unknown") for s in spec.get("steps", [])]
        candidate = CandidateRun(
            job_id=job.id,
            pipeline_spec=spec,
            plugin_ids=plugin_ids,
            is_baseline=(len(spec.get("steps", [])) == 0),
        )
        session.add(candidate)
        candidates.append(candidate)
    session.commit()
    for c in candidates:
        session.refresh(c)
    return candidates


def run_baseline_benchmark(
    candidate: CandidateRun,
    model_meta: dict,
    tokenizer,
    eval_texts: list[str],
    session: Session,
) -> Metric:
    from autoopt_ml.benchmark.harness import run_benchmark

    result = run_benchmark(
        model=model_meta,
        tokenizer=tokenizer,
        eval_texts=eval_texts,
        batch_sizes=[1],
        max_sequence_length=128,
        warmup_repetitions=5,
        timed_repetitions=20,
    )

    metric = Metric(
        candidate_id=candidate.id,
        task_metric_name="accuracy",
        task_metric_value=0.0,
        model_size_bytes=result.model_size_bytes,
        total_params=result.total_params,
        nonzero_params=result.nonzero_params,
        sparsity_pct=result.sparsity_pct,
        cold_start_latency_ms=result.cold_start_latency_ms,
        p50_latency_ms=result.p50_latency_ms,
        p95_latency_ms=result.p95_latency_ms,
        throughput_samples_per_sec=result.throughput_samples_per_sec,
        peak_ram_mb=result.peak_ram_mb,
        peak_vram_mb=result.peak_vram_mb,
        export_format=ExportFormat.PYTORCH_SAFETENSORS,
        runtime_backend=result.runtime_backend,
        optimization_duration_sec=0.0,
    )

    session.add(metric)
    session.commit()
    session.refresh(metric)

    return metric
