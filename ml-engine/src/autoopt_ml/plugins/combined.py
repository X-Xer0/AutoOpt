import os
from typing import Any

from .base import OptimizerPlugin, PluginConfig


class CombinedPipelinePlugin(OptimizerPlugin):
    plugin_id = "combined"
    plugin_name = "Combined Pipeline"
    description = "Composes multiple optimization techniques in sequence"

    def __init__(self, sub_plugins: list[OptimizerPlugin] | None = None):
        self.sub_plugins = sub_plugins or []

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
            "step": 0,
        }

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        current_model = prepared_state["model"]
        tokenizer = prepared_state["tokenizer"]
        config = prepared_state["config"]

        for plugin in self.sub_plugins:
            sub_config = getattr(config, plugin.plugin_id, PluginConfig())
            prepared = plugin.prepare(current_model, tokenizer, sub_config)
            current_model = plugin.execute(prepared)

        return current_model

    def export(self, result: Any, output_dir: str) -> list[str]:
        os.makedirs(output_dir, exist_ok=True)
        model = result
        state_dict = {}
        for k, v in model.state_dict().items():
            if hasattr(v, "cpu") and hasattr(v, "contiguous"):
                state_dict[k] = v.cpu().contiguous()
            else:
                state_dict[k] = v

        weights_path = os.path.join(output_dir, "model.safetensors")
        from safetensors.torch import save_file
        tensor_dict = {k: v for k, v in state_dict.items() if hasattr(v, "shape")}
        save_file(tensor_dict, weights_path)

        if hasattr(model, "config"):
            model.config.save_pretrained(output_dir)

        return [weights_path]
