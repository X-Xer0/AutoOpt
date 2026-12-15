from typing import Any

from .pareto import MetricVector


def _pct(numerator: float, denominator: float) -> float | None:
    return (numerator / denominator * 100) if denominator else None


def generate_recommendation(
    recommended_id: str,
    recommended_label: str,
    baseline: MetricVector,
    recommended: MetricVector,
    objective: str,
    constraints: dict[str, Any],
) -> str:
    size_pct = _pct(recommended.size_mb, baseline.size_mb)
    latency_pct = _pct(recommended.p95_latency_ms, baseline.p95_latency_ms)
    quality_pct = _pct(recommended.quality, baseline.quality)
    quality_text = (
        f"retains {quality_pct:.1f}% of baseline accuracy"
        if quality_pct is not None and baseline.quality > 0
        else "quality could not be measured for this run (retention unknown)"
    )
    return (
        f"'{recommended_label}' is recommended for the "
        f"'{objective.replace('_', ' ')}' objective "
        f"(constraints: max size {constraints.get('max_size_mb', 'N/A')} MB, "
        f"min quality retention {constraints.get('min_quality_retention_pct', 'N/A')}%). "
        f"Compared with the baseline, it changes artifact size by "
        f"{(size_pct - 100) if size_pct is not None else float('nan'):+.1f}%, "
        f"p95 latency by {(latency_pct - 100) if latency_pct is not None else float('nan'):+.1f}%, "
        f"and {quality_text}."
    )


def satisfies_constraints(
    candidate: MetricVector, baseline: MetricVector | None, constraints: dict[str, Any]
) -> bool:
    max_size = constraints.get("max_size_mb")
    if max_size is not None and candidate.size_mb > float(max_size):
        return False
    min_retention = constraints.get("min_quality_retention_pct")
    return not (
        min_retention is not None
        and baseline is not None
        and baseline.quality > 0
        and candidate.quality / baseline.quality * 100 < float(min_retention)
    )


def rank_candidates(
    pareto_ids: list[str],
    candidates: list[MetricVector],
    objective: str,
    constraints: dict[str, Any] | None = None,
    baseline: MetricVector | None = None,
) -> str | None:
    if not pareto_ids:
        return None
    constraints = constraints or {}
    pool = [c for c in candidates if c.candidate_id in pareto_ids]
    if not pool:
        return None

    constrained = [c for c in pool if satisfies_constraints(c, baseline, constraints)]
    if constrained:
        pool = constrained

    if objective == "smallest":
        return min(pool, key=lambda c: (c.size_mb, c.p95_latency_ms, -c.quality)).candidate_id
    if objective == "fastest":
        return min(pool, key=lambda c: (c.p95_latency_ms, c.size_mb, -c.quality)).candidate_id
    if objective == "lowest_memory":
        return min(pool, key=lambda c: (c.peak_ram_mb, c.size_mb, -c.quality)).candidate_id
    if objective == "best_quality_under_limit":
        return max(pool, key=lambda c: (c.quality, -c.size_mb)).candidate_id
    if objective == "balanced":
        # Normalized distance-to-ideal over size/latency/quality.
        def score(c: MetricVector) -> float:
            return (
                c.size_mb
                + c.p95_latency_ms
                + c.peak_ram_mb
                - 10 * c.quality
            )

        return min(pool, key=score).candidate_id
    raise ValueError(f"Unknown objective: {objective!r}")
