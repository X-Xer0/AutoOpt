from typing import Any

from .pareto import MetricVector


def generate_recommendation(
    recommended_id: str,
    recommended_label: str,
    baseline: MetricVector,
    recommended: MetricVector,
    objective: str,
    constraints: dict[str, Any],
) -> str:
    quality_pct = (recommended.quality / baseline.quality * 100) if baseline.quality else 100
    size_pct = (recommended.size_mb / baseline.size_mb * 100) if baseline.size_mb else 100
    latency_pct = (recommended.p95_latency_ms / baseline.p95_latency_ms * 100) if baseline.p95_latency_ms else 100

    return (
        f"'{recommended_label}' is recommended because it is the "
        f"{objective.replace('_', ' ')} candidate satisfying the constraints "
        f"(max size: {constraints.get('max_size_mb', 'N/A')} MB, "
        f"min quality retention: {constraints.get('min_quality_retention_pct', 'N/A')}%). "
        f"Compared with the baseline, it reduces artifact size by {100 - size_pct:.1f}%, "
        f"reduces p95 latency by {100 - latency_pct:.1f}%, "
        f"and retains {quality_pct:.1f}% of baseline accuracy."
    )


def rank_candidates(
    pareto_ids: list[str],
    candidates: list[MetricVector],
    objective: str,
) -> str | None:
    if not pareto_ids:
        return None

    pareto_candidates = [c for c in candidates if c.candidate_id in pareto_ids]

    if objective == "smallest":
        return min(pareto_candidates, key=lambda c: (c.size_mb, c.p95_latency_ms, -c.quality)).candidate_id
    elif objective == "fastest":
        return min(pareto_candidates, key=lambda c: (c.p95_latency_ms, c.size_mb, -c.quality)).candidate_id
    elif objective == "lowest_memory":
        return min(pareto_candidates, key=lambda c: (c.peak_ram_mb, c.size_mb, -c.quality)).candidate_id
    elif objective == "best_quality_under_limit":
        return max(pareto_candidates, key=lambda c: (c.quality, -c.size_mb)).candidate_id
    else:
        return pareto_candidates[0].candidate_id
