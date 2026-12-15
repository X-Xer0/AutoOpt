import math
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class BenchmarkResult:
    model_size_bytes: int = 0
    total_params: int = 0
    nonzero_params: int = 0
    sparsity_pct: float = 0.0
    # First-forward latency after load (mislabeled "cold start" historically;
    # it does not include weight/tokenizer loading).
    cold_start_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    throughput_samples_per_sec: float = 0.0
    # Peak RSS growth over the pre-benchmark baseline, in MB. In-process RSS
    # is cumulative, so this is a lower-bound delta, not an isolated peak.
    peak_ram_mb: float = 0.0
    peak_vram_mb: float | None = None
    export_format: str = "pytorch_safetensors"
    runtime_backend: str = "torch-cpu"
    batch_sizes: list[int] = field(default_factory=lambda: [1])
    raw_timings: dict[int, list[float]] = field(default_factory=dict)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, math.ceil(pct * len(sorted_vals)) - 1)
    return sorted_vals[idx]


def run_benchmark(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_texts: list[str],
    batch_sizes: list[int] | None = None,
    max_sequence_length: int = 128,
    warmup_repetitions: int = 10,
    timed_repetitions: int = 100,
) -> BenchmarkResult:
    if not eval_texts:
        raise ValueError("run_benchmark requires at least one eval text")
    if batch_sizes is None:
        batch_sizes = [1, 8, 32]
    if timed_repetitions < 1:
        raise ValueError("timed_repetitions must be >= 1")

    # Self-hosted: use the local GPU when present, CPU otherwise.
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    model.to(device)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def _sync() -> None:
        if use_cuda:
            torch.cuda.synchronize()

    result = BenchmarkResult()
    result.runtime_backend = "torch-cuda" if use_cuda else "torch-cpu"
    params = list(model.parameters())
    result.total_params = sum(p.numel() for p in params)
    # Actual stored bytes per dtype (INT8 params count 1 byte, FP32 count 4,
    # quantized tensors report their storage element size via element_size
    # on the underlying data where available).
    result.model_size_bytes = sum(p.numel() * p.element_size() for p in params)
    result.nonzero_params = 0
    for p in params:
        try:
            result.nonzero_params += int((p.detach() != 0).sum().item())
        except Exception:  # noqa: BLE001 - quantized params need dequantize
            result.nonzero_params += int(p.detach().float().ne(0).sum().item())
    result.sparsity_pct = (
        (1 - result.nonzero_params / result.total_params) * 100
        if result.total_params > 0
        else 0.0
    )

    eval_texts = eval_texts[: min(len(eval_texts), 512)]
    encoded = tokenizer(
        eval_texts,
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(input_ids[:1], attention_mask=attention_mask[:1])
    result.cold_start_latency_ms = (time.perf_counter() - t0) * 1000

    import psutil

    process = psutil.Process(os.getpid())
    baseline_ram = process.memory_info().rss
    peak_ram = baseline_ram

    for batch_size in batch_sizes:
        available_batch = min(batch_size, input_ids.size(0))
        if available_batch < 1:
            continue
        batch_input_ids = input_ids[:available_batch]
        batch_attention_mask = attention_mask[:available_batch]

        # Per-batch warmup so shape-dependent overhead does not leak into
        # the first timed rep of larger batches.
        for _ in range(min(2, warmup_repetitions)):
            with torch.no_grad():
                _ = model(batch_input_ids, attention_mask=batch_attention_mask)

        timings: list[float] = []
        for _ in range(timed_repetitions):
            _sync()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(batch_input_ids, attention_mask=batch_attention_mask)
            _sync()
            timings.append((time.perf_counter() - t0) * 1000)
            peak_ram = max(peak_ram, process.memory_info().rss)

        # Key by the batch actually run, not the requested one.
        result.raw_timings[available_batch] = timings
        mean_latency = statistics.mean(timings)
        throughput = available_batch / (mean_latency / 1000)
        result.throughput_samples_per_sec = max(
            result.throughput_samples_per_sec, throughput
        )

    batch1 = sorted(result.raw_timings.get(1, []))  # copy; never mutate raw
    if batch1:
        result.p50_latency_ms = _percentile(batch1, 0.50)
        result.p95_latency_ms = _percentile(batch1, 0.95)

    result.peak_ram_mb = max(0.0, (peak_ram - baseline_ram) / (1024 * 1024))
    if torch.cuda.is_available():
        result.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

    return result
