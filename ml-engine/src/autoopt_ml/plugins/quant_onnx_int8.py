import os
import tempfile
from typing import Any

import torch

from .base import OptimizerPlugin, PluginConfig


class OnnxInt8Plugin(OptimizerPlugin):
    plugin_id = "onnx_int8"
    plugin_name = "ONNX Runtime INT8"
    description = "Export to ONNX and apply dynamic INT8 quantization"

    def is_available(self) -> bool:
        try:
            import importlib
            importlib.import_module("onnx")
            importlib.import_module("onnxruntime")
            return True
        except ImportError:
            return False

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
        }

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        model = prepared_state["model"]
        model.eval()
        tokenizer = prepared_state["tokenizer"]
        config = prepared_state["config"]

        dummy_text = "This is a calibration input for ONNX export."
        encoded = tokenizer(
            dummy_text,
            padding="max_length",
            truncation=True,
            max_length=config.max_sequence_length,
            return_tensors="pt",
        )

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            onnx_path = tmp.name

        try:
            torch.onnx.export(
                model,
                (encoded["input_ids"], encoded["attention_mask"]),
                onnx_path,
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch_size"},
                    "attention_mask": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                },
                opset_version=14,
            )

            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantized_path = onnx_path.replace(".onnx", "_int8.onnx")
            quantize_dynamic(
                onnx_path,
                quantized_path,
                weight_type=QuantType.QInt8,
            )

            return {"format": "onnx", "path": quantized_path, "original_path": onnx_path}
        finally:
            if os.path.exists(onnx_path):
                os.remove(onnx_path)

    def export(self, result: Any, output_dir: str) -> list[str]:
        os.makedirs(output_dir, exist_ok=True)
        import shutil

        files = []
        if result.get("format") == "onnx":
            src = result["path"]
            dst = os.path.join(output_dir, "model_int8.onnx")
            shutil.copy(src, dst)
            files.append(dst)

        return files

    def cleanup(self, output_dir: str) -> None:
        super().cleanup(output_dir)
        if os.path.exists(output_dir):
            import shutil
            shutil.rmtree(output_dir, ignore_errors=True)
