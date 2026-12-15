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
        return {"model": model, "tokenizer": tokenizer, "config": config}

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        model = prepared_state["model"]
        model.eval()
        toker = prepared_state["tokenizer"]
        cfg = prepared_state["config"]

        dummy_text = "This is a calibration input for ONNX export."
        encoded = toker(
            dummy_text,
            padding="max_length",
            truncation=True,
            max_length=cfg.max_sequence_length,
            return_tensors="pt",
        )

        fd, onnx_path = tempfile.mkstemp(suffix=".onnx")
        os.close(fd)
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
                opset_version=18,
            )
        except Exception as exc:
            raise RuntimeError(
                f"ONNX export failed for plugin 'onnx_int8': {exc}"
            ) from exc

        quantized_path = onnx_path.replace(".onnx", "_int8.onnx")
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(onnx_path, quantized_path, weight_type=QuantType.QInt8)
        except Exception as exc:
            # Never silently ship FP32 under an INT8 name.
            for p in (onnx_path, quantized_path):
                try:
                    os.remove(p)
                except OSError:
                    pass
            raise RuntimeError(
                f"ONNX INT8 quantization failed for plugin 'onnx_int8': {exc}"
            ) from exc

        model._autoopt_onnx_quantized_path = quantized_path
        model._autoopt_onnx_raw_path = onnx_path
        return model

    def export(self, result: Any, output_dir: str) -> list[str]:
        os.makedirs(output_dir, exist_ok=True)
        quantized = getattr(result, "_autoopt_onnx_quantized_path", None)
        if not quantized or not os.path.exists(quantized):
            raise RuntimeError(
                "onnx_int8: quantized ONNX artifact missing (execute did not "
                "produce one); refusing to export an empty file list"
            )
        import shutil

        dst = os.path.join(output_dir, "model_int8.onnx")
        shutil.copy(quantized, dst)
        return [dst]

    def cleanup(self, output_dir: str) -> None:
        super().cleanup(output_dir)
