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
    cold_start_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    throughput_samples_per_sec: float = 0.0
    peak_ram_mb: float = 0.0
    peak_vram_mb: float | None = None
    export_format: str = "pytorch_safetensors"
    runtime_backend: str = "torch-cpu"
    batch_sizes: list[int] = field(default_factory=lambda: [1])
    raw_timings: dict[int, list[float]] = field(default_factory=dict)


def run_benchmark(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_texts: list[str],
    batch_sizes: list[int] | None = None,
    max_sequence_length: int = 128,
    warmup_repetitions: int = 10,
    timed_repetitions: int = 100,
) -> BenchmarkResult:
    if batch_sizes is None:
        batch_sizes = [1, 8, 32]

    device = torch.device("cpu")
    model.to(device)
    model.eval()

    result = BenchmarkResult()
    result.total_params = sum(p.numel() for p in model.parameters())
    result.model_size_bytes = result.total_params * 4
    result.nonzero_params = sum(
        (p != 0).sum().item() for p in model.parameters() if p.requires_grad
    )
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

    # Cold start timing
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(input_ids[:1], attention_mask=attention_mask[:1])
    t1 = time.perf_counter()
    result.cold_start_latency_ms = (t1 - t0) * 1000

    # Warmup
    for _ in range(warmup_repetitions):
        with torch.no_grad():
            _ = model(input_ids[:1], attention_mask=attention_mask[:1])

    import os

    import psutil

    process = psutil.Process(os.getpid())
    peak_ram = 0

    for batch_size in batch_sizes:
        available_batch = min(batch_size, input_ids.size(0))
        batch_input_ids = input_ids[:available_batch]
        batch_attention_mask = attention_mask[:available_batch]

        timings: list[float] = []
        for _ in range(timed_repetitions):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(batch_input_ids, attention_mask=batch_attention_mask)
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000)

            current_ram = process.memory_info().rss
            peak_ram = max(peak_ram, current_ram)

        result.raw_timings[batch_size] = timings

        if available_batch > 0:
            mean_latency = statistics.mean(timings)
            throughput = available_batch / (mean_latency / 1000)
            result.throughput_samples_per_sec = max(result.throughput_samples_per_sec, throughput)

    if result.raw_timings.get(1):
        all_timings = result.raw_timings[1]
        all_timings.sort()
        result.p50_latency_ms = all_timings[len(all_timings) // 2]
        result.p95_latency_ms = all_timings[int(len(all_timings) * 0.95)]

    result.peak_ram_mb = peak_ram / (1024 * 1024)

    if torch.cuda.is_available():
        result.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

    return result
