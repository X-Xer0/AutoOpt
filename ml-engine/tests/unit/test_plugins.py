"""Plugin honesty tests: distillation/pruning/ONNX must really transform
and produce loadable, correctly-labelled artifacts (or fail loudly)."""

import os
import tempfile

import pytest

TEXTS = ["great movie loved it", "terrible boring film", "happy day today", "sad rainy night"] * 4
LABELS = [1, 0, 1, 0] * 4


def test_distillation_requires_real_training_data():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.plugins.distillation import DistillationPlugin

    model, tokenizer = create_tiny_bert()
    plugin = DistillationPlugin()
    with pytest.raises(RuntimeError, match="requires real training data"):
        plugin.execute(plugin.prepare(model, tokenizer, PluginConfig()))


def test_distillation_trains_and_exports():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.plugins.distillation import DistillationPlugin

    model, tokenizer = create_tiny_bert()
    cfg = PluginConfig(
        max_sequence_length=16, train_texts=TEXTS, train_labels=LABELS,
        num_epochs=1, batch_size=4,
    )
    plugin = DistillationPlugin()
    student = plugin.execute(plugin.prepare(model, tokenizer, cfg))
    with tempfile.TemporaryDirectory() as d:
        files = plugin.export(student, d)
        assert os.path.exists(os.path.join(d, "model.safetensors"))
        assert files


def test_pruning_actually_shrinks():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.plugins.prune_attention_heads import AttentionHeadPruningPlugin

    model, tokenizer = create_tiny_bert()
    before = sum(p.numel() for p in model.parameters())
    cfg = PluginConfig(
        max_sequence_length=16, train_texts=TEXTS, train_labels=LABELS, pruning_ratio=0.5
    )
    plugin = AttentionHeadPruningPlugin()
    pruned = plugin.execute(plugin.prepare(model, tokenizer, cfg))
    after = sum(p.numel() for p in pruned.parameters())
    assert after < before
    assert pruned.config.num_attention_heads == 1

    with tempfile.TemporaryDirectory() as d:
        files = plugin.export(pruned, d)
        assert len(files) == 1 and files[0].endswith(".onnx")
        import onnxruntime as ort

        ort.InferenceSession(files[0], providers=["CPUExecutionProvider"])


def test_pruning_requires_calibration_texts():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.plugins.prune_attention_heads import AttentionHeadPruningPlugin

    model, tokenizer = create_tiny_bert()
    plugin = AttentionHeadPruningPlugin()
    with pytest.raises(RuntimeError, match="calibration texts"):
        plugin.execute(plugin.prepare(model, tokenizer, PluginConfig()))


def test_onnx_int8_exports_loadable():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.plugins.quant_onnx_int8 import OnnxInt8Plugin

    model, tokenizer = create_tiny_bert()
    plugin = OnnxInt8Plugin()
    result = plugin.execute(plugin.prepare(model, tokenizer, PluginConfig(max_sequence_length=16)))
    with tempfile.TemporaryDirectory() as d:
        files = plugin.export(result, d)
        assert files and files[0].endswith("model_int8.onnx")
        import onnxruntime as ort

        session = ort.InferenceSession(files[0], providers=["CPUExecutionProvider"])
        assert session is not None


def test_onnx_export_missing_artifact_raises():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.quant_onnx_int8 import OnnxInt8Plugin

    model, _ = create_tiny_bert()
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(RuntimeError, match="artifact missing"):
            OnnxInt8Plugin().export(model, d)


def test_combined_empty_pipeline_raises():
    from autoopt_ml.loading.model_factory import create_tiny_bert
    from autoopt_ml.plugins.base import PluginConfig
    from autoopt_ml.plugins.combined import CombinedPipelinePlugin

    model, tokenizer = create_tiny_bert()
    plugin = CombinedPipelinePlugin([])
    with pytest.raises(RuntimeError, match="no sub-plugins"):
        plugin.execute(plugin.prepare(model, tokenizer, PluginConfig()))
