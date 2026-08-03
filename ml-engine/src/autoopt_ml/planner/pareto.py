from dataclasses import dataclass


@dataclass
class MetricVector:
    candidate_id: str
    quality: float
    size_mb: float
    p95_latency_ms: float
    peak_ram_mb: float
    throughput: float


def compute_pareto_frontier(
    candidates: list[MetricVector],
) -> list[str]:
    pareto: list[str] = []
    n = len(candidates)

    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if dominates(candidates[j], candidates[i]):
                dominated = True
                break
        if not dominated:
            pareto.append(candidates[i].candidate_id)

    return pareto


def dominates(a: MetricVector, b: MetricVector) -> bool:
    at_least_as_good = (
        a.quality >= b.quality
        and a.size_mb <= b.size_mb
        and a.p95_latency_ms <= b.p95_latency_ms
        and a.peak_ram_mb <= b.peak_ram_mb
        and a.throughput >= b.throughput
    )
    strictly_better = (
        a.quality > b.quality
        or a.size_mb < b.size_mb
        or a.p95_latency_ms < b.p95_latency_ms
        or a.peak_ram_mb < b.peak_ram_mb
        or a.throughput > b.throughput
    )
    return at_least_as_good and strictly_better
