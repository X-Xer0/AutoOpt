from typing import Any

import torch

from .base import OptimizerPlugin, PluginConfig


class DynamicInt8Plugin(OptimizerPlugin):
    plugin_id = "dynamic_int8"
    plugin_name = "Dynamic INT8 Quantization (PyTorch)"
    description = "Post-training dynamic quantization to INT8 (CPU only)"

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {"model": model, "tokenizer": tokenizer, "config": config}

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        model = prepared_state["model"]
        model.eval()
        return torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )

    def export(self, result: Any, output_dir: str) -> list[str]:
        """Dynamically-quantized PyTorch weights cannot be faithfully stored
        as plain safetensors tensors, and a pickle (.pt) artifact is a code
        -execution hazard for downstream loaders. Fail loudly instead of
        silently shipping an unsafe or mislabelled file: use the ONNX
        INT8 plugin for a portable quantized artifact.
        """
        raise RuntimeError(
            "dynamic_int8: PyTorch dynamic-quantized weights have no safe "
            "standalone export format (safetensors cannot represent "
            "quantization metadata; torch.save pickle is unsafe). "
            "Use the onnx_int8 plugin for a quantized artifact."
        )
