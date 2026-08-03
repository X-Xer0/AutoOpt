import os
from typing import Any

import torch

from .base import OptimizerPlugin, PluginConfig


class DynamicInt8Plugin(OptimizerPlugin):
    plugin_id = "dynamic_int8"
    plugin_name = "Dynamic INT8 Quantization (PyTorch)"
    description = "Post-training dynamic quantization to INT8 (CPU only)"

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
        }

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        model = prepared_state["model"]
        model.eval()
        quantized = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        return quantized

    def export(self, result: Any, output_dir: str) -> list[str]:
        os.makedirs(output_dir, exist_ok=True)
        model = result
        model.eval()

        try:
            from safetensors.torch import save_file
            tensor_dict = {}
            for k, v in model.state_dict().items():
                if hasattr(v, "cpu") and hasattr(v, "contiguous"):
                    tensor_dict[k] = v.cpu().contiguous()
                elif hasattr(v, "dtype") and hasattr(v, "shape"):
                    tensor_dict[k] = v
            weights_path = os.path.join(output_dir, "model.safetensors")
            save_file(tensor_dict, weights_path)
        except Exception:  # noqa: BLE001
            state_dict = {}
            for k, v in model.state_dict().items():
                if hasattr(v, "cpu") and hasattr(v, "contiguous"):
                    state_dict[k] = v.cpu().contiguous()
                else:
                    state_dict[k] = v
            weights_path = os.path.join(output_dir, "model_quantized.pt")
            torch.save(state_dict, weights_path, _use_new_zipfile_serialization=True)

        config_path = os.path.join(output_dir, "config.json")
        if hasattr(model, "config"):
            model.config.save_pretrained(output_dir)
        else:
            import json
            with open(config_path, "w") as f:
                json.dump({"model_type": "quantized_dynamic"}, f)

        return [weights_path, config_path]
