"""Unit tests for planner, pareto, recommendation, and state machine."""
import pytest


def test_pareto_computation():
    from autoopt_ml.planner.pareto import MetricVector, compute_pareto_frontier

    candidates = [
        MetricVector("a", quality=0.9, size_mb=100, p95_latency_ms=10, peak_ram_mb=500, throughput=100),
        MetricVector("b", quality=0.85, size_mb=80, p95_latency_ms=8, peak_ram_mb=400, throughput=120),
        MetricVector("c", quality=0.7, size_mb=120, p95_latency_ms=15, peak_ram_mb=600, throughput=80),
    ]

    pareto = compute_pareto_frontier(candidates)
    assert "c" not in pareto
    # Neither a nor b dominates the other (a: higher quality, b: smaller/faster).
    assert "a" in pareto and "b" in pareto


def test_pareto_all_equal():
    from autoopt_ml.planner.pareto import MetricVector, compute_pareto_frontier

    candidates = [
        MetricVector("x", quality=0.9, size_mb=100, p95_latency_ms=10, peak_ram_mb=500, throughput=100),
        MetricVector("y", quality=0.9, size_mb=100, p95_latency_ms=10, peak_ram_mb=500, throughput=100),
    ]

    pareto = compute_pareto_frontier(candidates)
    assert len(pareto) == 2


def test_recommendation_smallest():
    from autoopt_ml.planner.pareto import MetricVector
    from autoopt_ml.planner.recommend import generate_recommendation

    baseline = MetricVector("baseline", quality=0.9, size_mb=100, p95_latency_ms=10, peak_ram_mb=500, throughput=100)
    recommended = MetricVector("rec", quality=0.85, size_mb=50, p95_latency_ms=7, peak_ram_mb=300, throughput=150)

    text = generate_recommendation(
        "rec", "ONNX INT8", baseline, recommended,
        objective="smallest",
        constraints={"max_size_mb": 80, "min_quality_retention_pct": 90},
    )

    assert "ONNX INT8" in text
    assert "baseline" in text.lower()
    assert "50.0%" in text


def test_state_machine_legal_transitions():
    from autoopt_api.models.model import CandidateStatus, JobStatus
    from autoopt_api.services.state_machine import transition_candidate, transition_job

    assert transition_job(JobStatus.CREATED, JobStatus.VALIDATING) == JobStatus.VALIDATING
    assert transition_candidate(CandidateStatus.QUEUED, CandidateStatus.RUNNING) == CandidateStatus.RUNNING
    assert transition_candidate(CandidateStatus.EVALUATING, CandidateStatus.FAILED_CONSTRAINT) == CandidateStatus.FAILED_CONSTRAINT


def test_state_machine_illegal_transition():
    from autoopt_api.models.model import JobStatus
    from autoopt_api.services.state_machine import transition_job

    with pytest.raises(ValueError, match="[iI]llegal"):
        transition_job(JobStatus.COMPLETED, JobStatus.RUNNING)


def test_candidate_generation():
    from autoopt_ml.planner.compatibility import generate_preset_candidates
    candidates = generate_preset_candidates()
    assert len(candidates) >= 1
    assert any(c.source == "preset" for c in candidates)
    baseline = [c for c in candidates if not c.steps]
    assert len(baseline) >= 1


def test_dominance():
    from autoopt_ml.planner.pareto import MetricVector, dominates

    a = MetricVector("a", quality=0.9, size_mb=50, p95_latency_ms=5, peak_ram_mb=300, throughput=200)
    b = MetricVector("b", quality=0.8, size_mb=100, p95_latency_ms=10, peak_ram_mb=500, throughput=100)

    assert dominates(a, b)
    assert not dominates(b, a)
