"""
Phase 2 Integration Test: Tiny-model baseline benchmark
Tests the full path: model creation -> benchmark harness -> BaselinePlugin export

Run with: python -m pytest ml-engine/tests/integration/test_baseline_benchmark.py -v
"""

import json
import os
import tempfile

from autoopt_ml.benchmark.harness import run_benchmark
from autoopt_ml.export.checksums import get_file_size, sha256_file
from autoopt_ml.loading.model_factory import create_tiny_bert
from autoopt_ml.plugins.base import PluginConfig
from autoopt_ml.plugins.baseline import BaselinePlugin


def test_create_tiny_bert():
    model, tokenizer = create_tiny_bert()
    assert model is not None
    assert tokenizer is not None
    num_params = sum(p.numel() for p in model.parameters())
    assert num_params > 0
    assert num_params < 10_000_000  # should be very small


def test_benchmark_harness_tiny_model():
    model, tokenizer = create_tiny_bert()
    eval_texts = [
        "This is a test sentence.",
        "Another example for benchmarking.",
        "Hello world.",
    ]

    result = run_benchmark(
        model=model,
        tokenizer=tokenizer,
        eval_texts=eval_texts,
        batch_sizes=[1],
        max_sequence_length=32,
        warmup_repetitions=5,
        timed_repetitions=20,
    )

    assert result.total_params > 0
    assert result.p50_latency_ms > 0
    assert result.p95_latency_ms > 0
    assert result.cold_start_latency_ms > 0
    # peak_ram_mb is RSS growth over baseline; 0 is legitimate for tiny models.
    assert result.peak_ram_mb >= 0
    assert result.throughput_samples_per_sec > 0

    print(f"  Model params: {result.total_params}")
    print(f"  P50 latency: {result.p50_latency_ms:.2f} ms")
    print(f"  P95 latency: {result.p95_latency_ms:.2f} ms")
    print(f"  Throughput: {result.throughput_samples_per_sec:.2f} samples/sec")
    print(f"  Peak RAM: {result.peak_ram_mb:.2f} MB")


def test_baseline_plugin_export():
    model, tokenizer = create_tiny_bert()
    plugin = BaselinePlugin()
    config = PluginConfig(max_sequence_length=32)

    prepared = plugin.prepare(model, tokenizer, config)

    with tempfile.TemporaryDirectory() as tmpdir:
        exported_files = plugin.export(prepared["model"], tmpdir)
        assert len(exported_files) > 0

        weights_path = os.path.join(tmpdir, "model.safetensors")
        assert os.path.exists(weights_path)

        checksum = sha256_file(weights_path)
        size = get_file_size(weights_path)

        print(f"  Exported artifact size: {size} bytes")
        print(f"  Checksum: {checksum[:16]}...")

        assert size > 0
        assert len(checksum) == 64


def test_full_baseline_pipeline():
    """End-to-end: create model -> benchmark -> export -> verify"""
    model, tokenizer = create_tiny_bert()
    eval_texts = ["Test sentence one.", "Test sentence two."]

    benchmark = run_benchmark(
        model=model,
        tokenizer=tokenizer,
        eval_texts=eval_texts,
        batch_sizes=[1],
        max_sequence_length=32,
        warmup_repetitions=3,
        timed_repetitions=10,
    )

    plugin = BaselinePlugin()
    config = PluginConfig(max_sequence_length=32)
    prepared = plugin.prepare(model, tokenizer, config)

    with tempfile.TemporaryDirectory() as tmpdir:
        files = plugin.export(prepared["model"], tmpdir)

        from autoopt_ml.export.manifest import build_manifest

        manifest = build_manifest(
            candidate_id="test-candidate-001",
            model_id="tiny-bert-fixture",
            model_revision="local",
            dataset_id="fixture-texts",
            plugin_id="baseline",
            hyperparameters={"max_sequence_length": 32},
            export_format="pytorch_safetensors",
            artifact_checksums=[sha256_file(f) for f in files],
            metrics={
                "total_params": benchmark.total_params,
                "p50_latency_ms": benchmark.p50_latency_ms,
                "p95_latency_ms": benchmark.p95_latency_ms,
                "cold_start_latency_ms": benchmark.cold_start_latency_ms,
                "throughput": benchmark.throughput_samples_per_sec,
                "peak_ram_mb": benchmark.peak_ram_mb,
                "model_size_bytes": sum(os.path.getsize(f) for f in files),
            },
            runtime_backend=benchmark.runtime_backend,
            hardware_info={"cpu": "test", "ram_mb": 7701},
        )

        assert manifest["candidate_id"] == "test-candidate-001"
        assert "metrics" in manifest
        assert manifest["metrics"]["total_params"] > 0
        assert "artifacts" in manifest

        print(f"\n  Manifest generated with {len(json.dumps(manifest))} chars")
        print("  All checks passed!")


if __name__ == "__main__":
    print("Testing create_tiny_bert...")
    test_create_tiny_bert()
    print("\nTesting benchmark_harness...")
    test_benchmark_harness_tiny_model()
    print("\nTesting baseline_plugin...")
    test_baseline_plugin_export()
    print("\nTesting full pipeline...")
    test_full_baseline_pipeline()
    print("\n=== All Phase 2 integration tests passed ===")
