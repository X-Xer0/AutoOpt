import os
from typing import Any

from safetensors.torch import save_file

from .base import OptimizerPlugin, PluginConfig


class BaselinePlugin(OptimizerPlugin):
    plugin_id = "baseline"
    plugin_name = "Baseline"
    description = "No optimization applied (reference benchmark)"

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
        }

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        return prepared_state["model"]

    def export(self, result: Any, output_dir: str) -> list[str]:
        os.makedirs(output_dir, exist_ok=True)
        model = result
        model.eval()

        state_dict = {}
        for k, v in model.state_dict().items():
            if hasattr(v, "cpu") and hasattr(v, "contiguous"):
                state_dict[k] = v.cpu().contiguous()
        weights_path = os.path.join(output_dir, "model.safetensors")
        save_file(state_dict, weights_path)

        config_path = os.path.join(output_dir, "config.json")
        if hasattr(model, "config"):
            model.config.save_pretrained(output_dir)
        else:
            with open(config_path, "w") as f:
                import json
                json.dump({"model_type": "unknown"}, f)

        return [weights_path, config_path]
