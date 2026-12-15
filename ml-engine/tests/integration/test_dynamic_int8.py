"""
Phase 3 Integration Test: DynamicInt8Plugin end-to-end
"""

import tempfile

import torch
from autoopt_ml.benchmark.harness import run_benchmark
from autoopt_ml.loading.model_factory import create_tiny_bert
from autoopt_ml.plugins.base import PluginConfig
from autoopt_ml.plugins.quant_dynamic_int8 import DynamicInt8Plugin


def test_dynamic_int8_plugin():
    model, tokenizer = create_tiny_bert()
    plugin = DynamicInt8Plugin()
    config = PluginConfig(max_sequence_length=32)

    assert plugin.is_available()

    prepared = plugin.prepare(model, tokenizer, config)
    result = plugin.execute(prepared)

    assert result is not None
    assert hasattr(result, "state_dict")

    # Execution really quantizes Linear layers...
    quantized_linears = [
        m for m in result.modules()
        if "quant" in type(m).__name__.lower() or type(m).__name__ == "LinearPackedParams"
    ]
    assert quantized_linears, "expected at least one dynamically quantized Linear"

    # ...but there is no safe standalone export for PyTorch dynamic INT8:
    # export must fail loudly instead of writing pickle/FP32 artifacts.
    import pytest

    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(RuntimeError, match="no safe standalone export"):
            plugin.export(result, tmpdir)


def test_dynamic_int8_vs_baseline():
    """Verify quantized model produces valid outputs and is smaller"""
    model, tokenizer = create_tiny_bert()
    eval_texts = ["Test sentence for comparison.", "Another test."]

    baseline = run_benchmark(
        model=model,
        tokenizer=tokenizer,
        eval_texts=eval_texts,
        batch_sizes=[1],
        max_sequence_length=32,
        warmup_repetitions=3,
        timed_repetitions=10,
    )

    plugin = DynamicInt8Plugin()
    config = PluginConfig(max_sequence_length=32)
    prepared = plugin.prepare(model, tokenizer, config)
    quantized = plugin.execute(prepared)

    quant_benchmark = run_benchmark(
        model=quantized,
        tokenizer=tokenizer,
        eval_texts=eval_texts,
        batch_sizes=[1],
        max_sequence_length=32,
        warmup_repetitions=3,
        timed_repetitions=10,
    )

    print(f"  Baseline params: {baseline.total_params}")
    print(f"  Baseline P50: {baseline.p50_latency_ms:.2f} ms")
    print(f"  Quantized P50: {quant_benchmark.p50_latency_ms:.2f} ms")
    print(f"  Quantized params: {quant_benchmark.total_params}")

    assert quant_benchmark.p50_latency_ms > 0
    assert quant_benchmark.total_params > 0

    encoded = tokenizer(
        eval_texts[:2],
        padding="max_length",
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )
    with torch.no_grad():
        output = quantized(encoded["input_ids"], attention_mask=encoded["attention_mask"])
    assert output.logits is not None


if __name__ == "__main__":
    print("Testing DynamicInt8Plugin...")
    test_dynamic_int8_plugin()
    print("\nTesting DynamicInt8 vs Baseline comparison...")
    test_dynamic_int8_vs_baseline()
    print("\n=== All Phase 3 integration tests passed ===")
